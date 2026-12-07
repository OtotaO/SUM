"""Meaning-layer MCP tools — the receipt family over stdio for agent swarms.

Coverage layers, mirroring ``test_mcp_server.py``:

  1. Validation gates and error classes per tool (no model, no crypto).
  2. Real verification against the COMMITTED goldens (BillSum meaning-risk
     receipt + the signed chain) — the same artifacts CI already replays,
     so no torch and no network.
  3. Minting round-trips with a fresh in-test Ed25519 key (BYO-key path) —
     mint -> the tool's own self-verify -> re-verify via verify_receipt.
  4. THE SWARM ACCEPTANCE SMOKE: 16 parallel ``verify_receipt`` calls on the
     committed chain golden, all green (the plan's D1 acceptance).

Model-judge paths (meaning_diff / depth_frontier scoring) are exercised only
up to their validation gates here: the [judge] extra never runs in per-PR CI
(the monthly judge-smoke canary owns that), and these tests must stay green
without torch.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

mcp = pytest.importorskip("mcp")
joserfc = pytest.importorskip(
    "joserfc", reason="[receipt-verify] extra not installed"
)
from joserfc.jwk import OKPKey  # noqa: E402

_REPO = Path(__file__).resolve().parents[1]
_MEANING_FIX = _REPO / "fixtures" / "meaning_receipts_billsum"
_CHAIN_FIX = _REPO / "fixtures" / "chain_receipts_billsum"
_PERSP_FIX = _REPO / "fixtures" / "perspective_receipts"


def _load(base: Path, name: str):
    return json.loads((base / name).read_text("utf-8"))


@pytest.fixture(scope="module")
def server():
    from sum_engine_internal.mcp_server import build_server
    return build_server()


def _tool(server, name):
    return server._tool_manager.get_tool(name).fn


@pytest.fixture(scope="module")
def billsum_golden():
    return {
        "receipt": _load(_MEANING_FIX, "meaning_risk_receipt.billsum.golden.json"),
        "jwks": _load(_MEANING_FIX, "jwks.json"),
        "losses": _load(_MEANING_FIX, "losses_billsum.json")["losses"],
    }


@pytest.fixture(scope="module")
def chain_golden():
    return {
        "chain": _load(_CHAIN_FIX, "chain_receipt.billsum.golden.json"),
        "hop1": _load(_CHAIN_FIX, "hop1_summarize.golden.json"),
        "hop2": _load(_CHAIN_FIX, "hop2_extractive.golden.json"),
        "jwks": _load(_CHAIN_FIX, "jwks.json"),
        "losses_e2e": _load(_CHAIN_FIX, "losses_e2e.json")["losses"],
    }


@pytest.fixture(scope="module")
def keypair():
    key = OKPKey.generate_key("Ed25519")
    private = key.as_dict(private=True)
    private.update(kid="mcp-test-key-1", alg="EdDSA", use="sig")
    return private


# --------------------------------------------------------------------------
# verify_receipt — validation gates
# --------------------------------------------------------------------------


def test_verify_receipt_rejects_non_dict_inputs(server):
    fn = _tool(server, "verify_receipt")
    out = asyncio.run(fn("not a dict", {"keys": []}))
    assert out["error_class"] == "schema"
    assert out["verified"] is False


def test_verify_receipt_rejects_unknown_schema(server):
    fn = _tool(server, "verify_receipt")
    out = asyncio.run(fn({"schema": "sum.bogus.v9"}, {"keys": []}))
    assert out["error_class"] == "schema"
    assert "sum.meaning_risk_receipt.v1" in out["errors"][0]


def test_verify_receipt_rejects_bad_losses(server, billsum_golden):
    fn = _tool(server, "verify_receipt")
    out = asyncio.run(
        fn(billsum_golden["receipt"], billsum_golden["jwks"], losses=[0.5, 2.0])
    )
    assert out["error_class"] == "schema"


# --------------------------------------------------------------------------
# verify_receipt — the committed goldens (real crypto, no judge)
# --------------------------------------------------------------------------


def test_verify_receipt_replays_billsum_golden(server, billsum_golden):
    fn = _tool(server, "verify_receipt")
    out = asyncio.run(
        fn(
            billsum_golden["receipt"],
            billsum_golden["jwks"],
            losses=billsum_golden["losses"],
        )
    )
    assert "error_class" not in out
    assert out["verified"] is True
    assert out["replayed"] is True
    assert out["schema"] == "sum.meaning_risk_receipt.v1"
    assert out["risk_upper_bound"] == pytest.approx(0.645438)
    assert out["controlled"] is True  # a decision only rides a replayed bound
    assert out["n"] == 64
    # The honesty layer rides the MCP verdict exactly as it rides the CLI's.
    assert "proxy_caveat" in out
    assert "not a substitute for human review" in out["proxy_caveat"].lower()
    assert "parallel" in out["concurrency"]


def test_verify_receipt_full_chain_replay(server, chain_golden):
    fn = _tool(server, "verify_receipt")
    out = asyncio.run(
        fn(
            chain_golden["chain"],
            chain_golden["jwks"],
            losses=chain_golden["losses_e2e"],
            hops=[chain_golden["hop1"], chain_golden["hop2"]],
        )
    )
    assert "error_class" not in out
    assert out["verified"] is True
    assert out["hop_envelopes_checked"] is True and "hops_replayed" not in out
    assert out["end_to_end_replayed"] is True and out["replayed"] is True
    assert out["n_hops"] == 2
    # Hop envelopes confirm signatures and mirrors, not per-hop bound
    # arithmetic, so the budget stays the issuer's assertion even with hops
    # and end-to-end losses supplied; no derived confidence is shown.
    assert out["issuer_asserted_budget"] == pytest.approx(1.354628)
    assert "budget" not in out and "joint_confidence" not in out
    assert out["joint_delta"] == pytest.approx(0.10)
    assert out["statistical_scope"] == "not_declared"
    # The no-triangle honesty line rides every chain verdict.
    assert "directed loss" in out["budget_scope"]
    # The golden signs the earlier unconditional wording: an unsigned note says so.
    assert "earlier unconditional wording" in out["budget_scope_note"]


def test_chain_verdict_replayed_only_with_end_to_end_losses(server, chain_golden):
    """Hop envelopes alone replay no bound arithmetic, so `replayed` stays
    false; they are reported as `hop_envelopes_checked`."""
    fn = _tool(server, "verify_receipt")
    out = asyncio.run(fn(
        chain_golden["chain"], chain_golden["jwks"],
        hops=[chain_golden["hop1"], chain_golden["hop2"]],
    ))
    assert out["verified"] is True
    assert out["replayed"] is False and out["end_to_end_replayed"] is False
    assert out["hop_envelopes_checked"] is True and "hops_replayed" not in out


def test_verify_receipt_without_losses_labels_bound_issuer_asserted(server, billsum_golden):
    """No losses: nothing was replayed, so no `controlled` decision, the bound
    is the issuer's assertion, and the caveat must not claim a replay."""
    fn = _tool(server, "verify_receipt")
    out = asyncio.run(fn(billsum_golden["receipt"], billsum_golden["jwks"]))
    assert out["verified"] is True and out["replayed"] is False
    assert "controlled" not in out and "risk_upper_bound" not in out
    assert out["issuer_asserted_risk_upper_bound"] == pytest.approx(0.645438)
    assert "replayed bound" not in out["proxy_caveat"]
    assert (out["n"], out["method"], out["delta"]) == (64, "hoeffding", 0.05)
    assert out["statistical_scope"] == "not_declared"
    assert out["sampling_status"] == "not_declared"


def test_verify_receipt_rejects_tampered_bound(server, billsum_golden):
    import copy
    fn = _tool(server, "verify_receipt")
    tampered = copy.deepcopy(billsum_golden["receipt"])
    tampered["payload"]["risk_upper_bound_micro"] -= 1
    out = asyncio.run(
        fn(tampered, billsum_golden["jwks"], losses=billsum_golden["losses"])
    )
    assert out["verified"] is False
    assert out["error_class"] in {"signature", "structural"}


def test_verify_receipt_rejects_reordered_hops(server, chain_golden):
    fn = _tool(server, "verify_receipt")
    out = asyncio.run(
        fn(
            chain_golden["chain"],
            chain_golden["jwks"],
            hops=[chain_golden["hop2"], chain_golden["hop1"]],  # order flipped
        )
    )
    assert out["verified"] is False
    assert out["error_class"] in {"signature", "structural"}


# --------------------------------------------------------------------------
# THE SWARM SMOKE — 16 parallel verifications, all green (D1 acceptance)
# --------------------------------------------------------------------------


def test_sixteen_parallel_chain_verifications_all_green(server, chain_golden):
    fn = _tool(server, "verify_receipt")

    async def _swarm():
        calls = [
            fn(
                chain_golden["chain"],
                chain_golden["jwks"],
                losses=chain_golden["losses_e2e"],
                hops=[chain_golden["hop1"], chain_golden["hop2"]],
            )
            for _ in range(16)
        ]
        return await asyncio.gather(*calls)

    results = asyncio.run(_swarm())
    assert len(results) == 16
    for out in results:
        assert "error_class" not in out, out
        assert out["verified"] is True
        assert out["hop_envelopes_checked"] is True
        assert out["issuer_asserted_budget"] == pytest.approx(1.354628)


# --------------------------------------------------------------------------
# meaning_diff / depth_frontier — validation gates (no model load)
# --------------------------------------------------------------------------


def test_meaning_diff_rejects_lexical(server):
    fn = _tool(server, "meaning_diff")
    out = asyncio.run(fn("a source.", "a rendering.", scorer="lexical"))
    assert out["error_class"] == "schema"
    assert "entailment" in out["errors"][0]


def test_meaning_diff_rejects_empty_source(server):
    fn = _tool(server, "meaning_diff")
    out = asyncio.run(fn("   ", "a rendering.", scorer="nli"))
    assert out["error_class"] == "schema"


def test_meaning_diff_rejects_oversized_input(server):
    from sum_engine_internal.mcp_server.meaning_tools import MAX_TEXT_CHARS
    fn = _tool(server, "meaning_diff")
    out = asyncio.run(fn("x" * (MAX_TEXT_CHARS + 1), "a rendering.", scorer="nli"))
    assert out["error_class"] == "input_too_large"


def test_depth_frontier_rejects_empty_versions(server):
    fn = _tool(server, "depth_frontier")
    out = asyncio.run(fn("a source.", [], scorer="nli"))
    assert out["error_class"] == "schema"


def test_depth_frontier_caps_version_count(server):
    from sum_engine_internal.mcp_server.meaning_tools import MAX_VERSIONS
    fn = _tool(server, "depth_frontier")
    out = asyncio.run(
        fn("a source.", ["v"] * (MAX_VERSIONS + 1), scorer="nli")
    )
    assert out["error_class"] == "input_too_large"


# --------------------------------------------------------------------------
# mint tools — key policy + BYO-losses round trip
# --------------------------------------------------------------------------


def test_mint_refuses_missing_private_key(server):
    fn = _tool(server, "mint_meaning_receipt")
    out = asyncio.run(
        fn(
            private_jwk={},  # no key material
            kid="k", corpus_id="c", transform="t", loss_definition="l",
            losses=[0.1, 0.2],
            scorer_name="test-scorer",
        )
    )
    assert out["error_class"] == "schema"
    assert "never generates or stores key material" in out["errors"][0]


def test_mint_refuses_public_only_jwk(server, keypair):
    fn = _tool(server, "mint_meaning_receipt")
    public_only = {k: v for k, v in keypair.items() if k != "d"}
    out = asyncio.run(
        fn(
            private_jwk=public_only,
            kid="k", corpus_id="c", transform="t", loss_definition="l",
            losses=[0.1, 0.2],
            scorer_name="test-scorer",
        )
    )
    assert out["error_class"] == "schema"


def test_mint_requires_exactly_one_evidence_mode(server, keypair):
    fn = _tool(server, "mint_meaning_receipt")
    out = asyncio.run(
        fn(
            private_jwk=keypair, kid="k", corpus_id="c", transform="t",
            loss_definition="l",  # neither losses nor pairs
        )
    )
    assert out["error_class"] == "schema"
    assert "exactly one" in out["errors"][0]


def test_mint_caps_pair_count(server, keypair):
    """The judged corpus is capped by COUNT. Fail closed, name the limit,
    never truncate: a receipt minted over a silently shortened corpus would
    certify a different corpus than the ``corpus_id`` it names."""
    from sum_engine_internal.mcp_server.meaning_tools import MAX_PAIRS
    fn = _tool(server, "mint_meaning_receipt")
    out = asyncio.run(
        fn(
            private_jwk=keypair, kid="k", corpus_id="c", transform="t",
            loss_definition="l",
            pairs=[{"source": "a source.", "rendering": "a rendering."}]
                  * (MAX_PAIRS + 1),
        )
    )
    assert out["error_class"] == "input_too_large"
    assert str(MAX_PAIRS) in out["errors"][0]
    # No receipt escapes on the refusal path.
    assert "receipt" not in out


def test_mint_caps_pair_total_chars(server, keypair):
    """Count alone is not enough: MAX_PAIRS entries each at the per-field
    prose cap would still be hundreds of MB. The aggregate cap fires on a
    pair list that is well under the count cap."""
    from sum_engine_internal.mcp_server.meaning_tools import (
        MAX_PAIRS,
        MAX_PAIRS_TOTAL_CHARS,
        MAX_TEXT_CHARS,
    )
    fn = _tool(server, "mint_meaning_receipt")
    n = MAX_PAIRS_TOTAL_CHARS // (2 * MAX_TEXT_CHARS) + 1  # 26 pairs
    assert n <= MAX_PAIRS  # the COUNT cap must not be what fires here
    big = {"source": "x" * MAX_TEXT_CHARS, "rendering": "y" * MAX_TEXT_CHARS}
    out = asyncio.run(
        fn(
            private_jwk=keypair, kid="k", corpus_id="c", transform="t",
            loss_definition="l", pairs=[dict(big) for _ in range(n)],
        )
    )
    assert out["error_class"] == "input_too_large"
    assert str(MAX_PAIRS_TOTAL_CHARS) in out["errors"][0]
    assert "receipt" not in out


def test_real_binding_gate_corpus_passes_the_pair_caps():
    """The largest corpus this project has ever certified — the committed
    BillSum binding-gate corpus, n=64 — sails through both caps untouched.
    This is what makes the numbers honest rather than arbitrary."""
    from sum_engine_internal.mcp_server.meaning_tools import _validate_pairs
    corpus = _load(_MEANING_FIX, "corpus_billsum_test_first64.json")["pairs"]
    assert len(corpus) == 64
    assert _validate_pairs(corpus) is None


def test_mint_normal_pair_count_is_not_capped(server, keypair):
    """A normal-sized pairs request passes the size gate and reaches the
    scorer gate. scorer='lexical' is used so the assertion is deterministic
    everywhere (no model load, no [judge] extra): the rejection that comes
    back is the scorer policy, NOT the cap."""
    fn = _tool(server, "mint_meaning_receipt")
    out = asyncio.run(
        fn(
            private_jwk=keypair, kid="k", corpus_id="c", transform="t",
            loss_definition="l",
            pairs=[
                {"source": f"source {i}.", "rendering": f"rendering {i}."}
                for i in range(3)
            ],
            scorer="lexical",
        )
    )
    assert out["error_class"] == "schema"
    assert "scorer must be" in out["errors"][0]


def test_verify_receipt_caps_jwks_key_count(server, billsum_golden):
    """An oversized caller JWKS is a work amplifier, not a key directory."""
    from sum_engine_internal.mcp_server.meaning_tools import MAX_JWKS_KEYS
    fn = _tool(server, "verify_receipt")
    key = billsum_golden["jwks"]["keys"][0]
    fat = {"keys": [dict(key, kid=f"k{i}") for i in range(MAX_JWKS_KEYS + 1)]}
    out = asyncio.run(fn(billsum_golden["receipt"], fat))
    assert out["error_class"] == "input_too_large"
    assert out["verified"] is False
    # The same receipt with its real (1-key) JWKS still verifies.
    ok = asyncio.run(
        fn(billsum_golden["receipt"], billsum_golden["jwks"])
    )
    assert ok["verified"] is True


def test_mint_chain_caps_hops_jwks_key_count(server, keypair, chain_golden):
    from sum_engine_internal.mcp_server.meaning_tools import MAX_JWKS_KEYS
    fn = _tool(server, "mint_chain_receipt")
    key = chain_golden["jwks"]["keys"][0]
    fat = {"keys": [dict(key, kid=f"k{i}") for i in range(MAX_JWKS_KEYS + 1)]}
    out = asyncio.run(
        fn(
            private_jwk=keypair, kid="k",
            hop_envelopes=[chain_golden["hop1"], chain_golden["hop2"]],
            hops_jwks=fat,
        )
    )
    assert out["error_class"] == "input_too_large"
    assert "receipt" not in out


def test_mint_byo_losses_requires_scorer_name(server, keypair):
    fn = _tool(server, "mint_meaning_receipt")
    out = asyncio.run(
        fn(
            private_jwk=keypair, kid="k", corpus_id="c", transform="t",
            loss_definition="l", losses=[0.1, 0.2],
        )
    )
    assert out["error_class"] == "schema"
    assert "scorer_name" in out["errors"][0]


def test_mint_meaning_receipt_roundtrip_and_reverify(server, keypair):
    """BYO losses -> mint -> the tool's own self-verify -> independent
    re-verify through verify_receipt. The receipt and the small-n warning
    both come back; the private key never does."""
    mint = _tool(server, "mint_meaning_receipt")
    verify = _tool(server, "verify_receipt")
    losses = [0.1, 0.2, 0.15, 0.05, 0.3, 0.25, 0.1, 0.2]
    out = asyncio.run(
        mint(
            private_jwk=keypair,
            kid="mcp-test-key-1",
            corpus_id="mcp-test-corpus",
            transform="compress:test",
            loss_definition="1 - recall of source claims (test)",
            losses=losses,
            scorer_name="test-scorer",
            scorer_version="1",
            method="hoeffding",
        )
    )
    assert "error_class" not in out, out
    assert out["verdict"]["verified"] is True
    assert out["verdict"]["replayed"] is True
    assert out["verdict"]["n"] == 8
    assert any("n=8 is small" in w for w in out["warnings"])
    assert "proxy_caveat" in out["verdict"]
    # Key hygiene: no private material anywhere in the result.
    assert "d" not in out["public_jwks"]["keys"][0]
    assert keypair["d"] not in json.dumps(out["receipt"])
    assert keypair["d"] not in json.dumps(out["public_jwks"])
    # Independent re-verify through the other tool.
    out2 = asyncio.run(
        verify(out["receipt"], out["public_jwks"], losses=losses)
    )
    assert out2["verified"] is True and out2["replayed"] is True


def test_mint_chain_receipt_roundtrip(server, keypair):
    """Two minted hops -> mint_chain_receipt -> verified chain with the
    budget_scope honesty field, re-verified independently."""
    mint = _tool(server, "mint_meaning_receipt")
    mint_chain = _tool(server, "mint_chain_receipt")
    verify = _tool(server, "verify_receipt")

    def _hop(transform, losses):
        out = asyncio.run(
            mint(
                private_jwk=keypair, kid="mcp-test-key-1",
                corpus_id="mcp-test-corpus", transform=transform,
                loss_definition="1 - recall of source claims (test)",
                losses=losses, scorer_name="test-scorer", scorer_version="1",
                method="hoeffding",
            )
        )
        assert "error_class" not in out, out
        return out["receipt"], out["public_jwks"]

    hop1, jwks = _hop("compress:test", [0.1, 0.2, 0.15, 0.05] * 8)
    hop2, _ = _hop("translate:test", [0.05, 0.1, 0.1, 0.2] * 8)
    e2e = [0.2, 0.3, 0.25, 0.15] * 8

    out = asyncio.run(
        mint_chain(
            private_jwk=keypair, kid="mcp-test-key-1",
            hop_envelopes=[hop1, hop2],
            end_to_end_losses=e2e,
            scorer_name="test-scorer",
            loss_definition="direct source->final loss (test)",
        )
    )
    assert "error_class" not in out, out
    assert out["verdict"]["verified"] is True
    assert out["verdict"]["n_hops"] == 2
    assert "directed loss" in out["verdict"]["budget_scope"]
    assert "joint_confidence" not in out["verdict"] and "budget" not in out["verdict"]
    assert out["verdict"]["joint_delta"] == pytest.approx(0.10)
    assert keypair["d"] not in json.dumps(out["receipt"])
    assert keypair["d"] not in json.dumps(out["public_jwks"])

    out2 = asyncio.run(
        verify(
            out["receipt"], out["public_jwks"],
            losses=e2e, hops=[hop1, hop2],
        )
    )
    assert out2["verified"] is True
    assert out2["hop_envelopes_checked"] is True and out2["end_to_end_replayed"] is True
    # A newly minted chain signs the conditional budget_scope: no note.
    assert out2["budget_scope"].startswith("budget_micro is the sum of the per-hop")
    assert "budget_scope_note" not in out2


def test_mint_chain_requires_two_hops(server, keypair):
    fn = _tool(server, "mint_chain_receipt")
    out = asyncio.run(
        fn(private_jwk=keypair, kid="k", hop_envelopes=[{"schema": "x"}])
    )
    assert out["error_class"] == "schema"


# --------------------------------------------------------------------------
# 2026-07-31 review regressions (#7, #8, #12)
# --------------------------------------------------------------------------


def test_mint_chain_strips_private_d_from_merged_hops_jwks(server, keypair):
    """#7: a caller who passes the PRIVATE hop signing JWKS to hops_jwks must
    NOT get 'd' republished in the returned public_jwks (callers distribute
    that field)."""
    mint = _tool(server, "mint_meaning_receipt")
    mint_chain = _tool(server, "mint_chain_receipt")

    def _hop(transform, losses):
        out = asyncio.run(mint(
            private_jwk=keypair, kid="mcp-test-key-1",
            corpus_id="c", transform=transform,
            loss_definition="d", losses=losses,
            scorer_name="s", scorer_version="1", method="hoeffding",
        ))
        assert "error_class" not in out, out
        return out["receipt"]

    hop1 = _hop("compress:test", [0.1, 0.2, 0.15, 0.05] * 8)
    hop2 = _hop("translate:test", [0.05, 0.1, 0.1, 0.2] * 8)
    out = asyncio.run(mint_chain(
        private_jwk=keypair, kid="mcp-test-key-1",
        hop_envelopes=[hop1, hop2],
        hops_jwks={"keys": [dict(keypair)]},   # the PRIVATE jwk, by mistake
    ))
    assert "error_class" not in out, out
    for k in out["public_jwks"]["keys"]:
        assert "d" not in k, "private 'd' leaked into public_jwks via hops_jwks"
    assert keypair["d"] not in json.dumps(out["public_jwks"])


def test_mint_meaning_rejects_non_string_scorer_fields(server, keypair):
    """#8: scorer_name / scorer_version must be strings — a dict/list must not
    ride into the signed payload."""
    mint = _tool(server, "mint_meaning_receipt")
    losses = [0.1, 0.2, 0.15, 0.05, 0.3, 0.25, 0.1, 0.2]
    base = dict(
        private_jwk=keypair, kid="mcp-test-key-1", corpus_id="c",
        transform="t", loss_definition="d", losses=losses, method="hoeffding",
    )
    out = asyncio.run(mint(**base, scorer_name={"injected": "dict"}, scorer_version="1"))
    assert out["error_class"] == "schema"
    out = asyncio.run(mint(**base, scorer_name="s", scorer_version=["list", 1]))
    assert out["error_class"] == "schema"


@pytest.mark.parametrize("alpha", [1e10, 1.5, -0.1, float("inf"), float("nan"), 10**400])
def test_mint_meaning_refuses_alpha_target_outside_the_unit_interval(server, keypair, alpha):
    """1e10, 1.5 and -0.1 were signed (1e10 as alpha_target_micro = 10**16),
    and inf and nan came back as internal errors naming only OverflowError or
    ValueError. Each is now a schema error naming alpha_target, as is an int
    too large for a float (10**400)."""
    mint = _tool(server, "mint_meaning_receipt")
    out = asyncio.run(mint(
        private_jwk=keypair, kid="mcp-test-key-1", corpus_id="c", transform="t",
        loss_definition="d", losses=[0.1, 0.2, 0.15, 0.05, 0.3, 0.25, 0.1, 0.2],
        scorer_name="s", scorer_version="1", method="hoeffding", alpha_target=alpha,
    ))
    assert out.get("error_class") == "schema", out
    assert "alpha_target must be a number in [0, 1]" in out["errors"][0]
    assert "receipt" not in out


def test_verify_receipt_rejects_perspective_with_named_schemas(server):
    """#12: the research-tier perspective schema is not in the offline SDK path;
    verify_receipt must reject it cleanly and name the four supported schemas
    (the contract the docstring now advertises)."""
    fn = _tool(server, "verify_receipt")
    persp = _PERSP_FIX / "perspective_risk_receipt.golden.json"
    if not persp.exists():
        pytest.skip("perspective golden fixture not present")
    receipt = json.loads(persp.read_text())
    out = asyncio.run(fn(receipt, {"keys": []}))
    assert out["verified"] is False
    assert out["error_class"] == "schema"
    assert "sum.meaning_risk_receipt.v1" in out["errors"][0]


# ---------------------------------------------------------------------------
# meaning_diff SUCCESS path — the layer this file's header said was uncovered.
#
# Regression pin for a bug that made the tool 100% broken on EVERY call since
# it shipped: the result builder read ``r.added_claims``, which MeaningReadout
# has never had (the field is ``unsupported_claims``). Every invocation paid
# the full judge cost, then died on AttributeError swallowed into a generic
# ``internal`` error. No test drove the success path because the [judge] extra
# never runs in per-PR CI -- so the judge is stubbed here and the REAL
# MeaningReadout dataclass is constructed, which keeps the test torch-free
# while still failing if the dataclass is renamed again.
# ---------------------------------------------------------------------------

def _entails(premise: str, hypothesis: str) -> bool:
    """Deterministic, model-free judge: containment. Enough to drive the
    REAL readout builder so the dataclass carries its REAL field types."""
    return hypothesis.strip().lower() in premise.lower()


def _stub_readout(source="a claim. another claim.", rendering="a claim. an invented claim."):
    """Build the readout through the real ``explain_meaning_loss`` rather
    than by hand.

    The previous stub hand-typed ``source_claims=("a claim", ...)`` for a
    field the dataclass declares ``int`` (it is ``len(src)``). The tool then
    called ``list()`` on it, which works on a tuple and raises TypeError on
    the int the real judge produces. So the pin passed while production
    crashed on every call. Going through the real builder means the stub can
    only ever carry the types production carries.
    """
    from sum_engine_internal.research.meaning.meaning_loss import explain_meaning_loss
    return explain_meaning_loss(
        source, rendering, entails=_entails, judge_name="stub-judge", judge_version="0",
    )


class _StubScorer:
    name = "stub-judge"
    version = "0"

    def explain(self, source, rendering):
        return _stub_readout(source, rendering)


@pytest.fixture
def stub_judge(monkeypatch):
    from sum_engine_internal.mcp_server import meaning_tools as mt
    monkeypatch.setattr(mt, "_need_research_extra", lambda: None)
    monkeypatch.setattr(mt, "_load_scorer", lambda scorer: (_StubScorer(), None))
    return mt


def test_meaning_diff_success_returns_the_documented_shape(server, stub_judge):
    """The docstring promises these keys. Before the fix, NONE were returned."""
    fn = _tool(server, "meaning_diff")
    out = asyncio.run(fn(source="a claim. another claim.", rendering="a claim."))

    assert "error_class" not in out, f"meaning_diff failed: {out}"
    for key in (
        "loss", "recall", "fidelity", "source_claims", "preserved_claims",
        "dropped_claims", "added_claims", "scorer", "scorer_version",
        "scope", "concurrency",
    ):
        assert key in out, f"documented key {key!r} missing from meaning_diff result"


def test_meaning_diff_added_claims_carries_the_unsupported_sentences(server, stub_judge):
    """``added_claims`` on the wire is MeaningReadout.unsupported_claims.

    This is the exact assertion the original bug failed: the builder reached
    for an attribute that does not exist on the readout.
    """
    fn = _tool(server, "meaning_diff")
    out = asyncio.run(fn(
        source="a claim. another claim.", rendering="a claim. an invented claim.",
    ))

    assert any("invented" in c for c in out["added_claims"]), out
    assert any("another" in c for c in out["dropped_claims"]), out
    # Counts, not sentences: MeaningReadout.source_claims and
    # preserved_claims are ints (len(src), len(src) - len(dropped)).
    assert out["source_claims"] == 2, out
    assert out["preserved_claims"] == 1, out


def test_meaning_diff_count_fields_are_ints_like_the_dataclass():
    """Pin the field TYPES against the dataclass annotations, so a future
    stub cannot drift back to tuples and hide a TypeError in production."""
    import dataclasses
    from sum_engine_internal.research.meaning.meaning_loss import MeaningReadout
    ann = {f.name: f.type for f in dataclasses.fields(MeaningReadout)}
    r = _stub_readout()
    for name in ("source_claims", "preserved_claims", "transform_claims"):
        assert ann[name] in ("int", int), (name, ann[name])
        assert isinstance(getattr(r, name), int), (name, type(getattr(r, name)))


def test_meaning_readout_has_no_added_claims_attribute():
    """Pins WHY the wire key is renamed, so nobody 'fixes' it back.

    If MeaningReadout ever grows a real ``added_claims`` field this test fails
    loudly and the rename in meaning_tools can be reconsidered deliberately.
    """
    assert not hasattr(_stub_readout(), "added_claims")


def test_meaning_diff_result_carries_the_scope_caveat(server, stub_judge):
    """A per-document MEASUREMENT must never be presentable as a bound."""
    fn = _tool(server, "meaning_diff")
    out = asyncio.run(fn(source="a claim. another claim.", rendering="a claim."))
    assert out["scope"]
    assert "bound" in out["scope"].lower() or "measurement" in out["scope"].lower()


@pytest.mark.parametrize("fixture", [
    "render_receipts/tampered_signature.json",
    "render_receipts/tampered_model.json",
    "transform_receipts/tampered_input_hash.json",
])
def test_verify_receipt_classes_render_failures_as_signature(server, fixture):
    """Render and transform verifiers raise VerifyError, a subclass of
    JoseEnvelopeError. The classifier used to match exact class names and
    reported these as internal errors."""
    fn = _tool(server, "verify_receipt")
    case = _load(_REPO / "fixtures", fixture)
    out = asyncio.run(fn(case["receipt"], case["jwks"]))
    assert out["verified"] is False
    assert out["error_class"] == "signature", out


@pytest.mark.parametrize("field", ["kid", "corpus_id"])
def test_mint_tools_report_a_signer_refusal_as_a_schema_error(server, keypair, field):
    """sign_jose_envelope refuses a kid that makes the protected header longer
    than the verifiers take, and a payload over their limit. mint_meaning_receipt
    returned that as an internal error naming only ValueError, and
    mint_chain_receipt as an internal error; it is the caller's input, so it is
    a schema error that gives the reason."""
    mint = _tool(server, "mint_meaning_receipt")
    mint_chain = _tool(server, "mint_chain_receipt")
    base = dict(
        private_jwk=keypair, kid="mcp-test-key-1", corpus_id="c", transform="t",
        loss_definition="d", losses=[0.1, 0.2, 0.15, 0.05] * 8,
        scorer_name="s", scorer_version="1", method="hoeffding",
    )
    bad = {"kid": "k" * 400} if field == "kid" else {"corpus_id": "c" * 130_000}
    out = asyncio.run(mint(**{**base, **bad}))
    assert out.get("error_class") == "schema", out
    assert "the limit is" in out["errors"][0]
    if field != "kid":
        return
    hop = asyncio.run(mint(**base))
    assert "error_class" not in hop, hop
    out = asyncio.run(mint_chain(
        private_jwk=keypair, kid="k" * 400, hop_envelopes=[hop["receipt"], hop["receipt"]],
        end_to_end_losses=[0.2, 0.3, 0.25, 0.15] * 8, scorer_name="s", loss_definition="d",
    ))
    assert out.get("error_class") == "schema", out
    assert "shorten the kid" in out["errors"][0]


def test_mint_chain_reports_a_hop_number_above_2_53_as_a_schema_error(server, keypair):
    """The chain payload copies each hop's n. A hop with n above 2^53 - 1
    (signed here over Python's bytes, since sign_jose_envelope refuses it)
    makes the signer refuse the chain: a schema error with the reason, as for
    its size limits. Before, it was an internal error."""
    import base64
    import copy

    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from sum_engine_internal.infrastructure.jcs import canonicalize

    mint = _tool(server, "mint_meaning_receipt")
    mint_chain = _tool(server, "mint_chain_receipt")
    hop = asyncio.run(mint(
        private_jwk=keypair, kid="mcp-test-key-1", corpus_id="c", transform="t",
        loss_definition="d", losses=[0.1, 0.2, 0.15, 0.05] * 8,
        scorer_name="s", scorer_version="1", method="hoeffding",
    ))
    assert "error_class" not in hop, hop
    big = copy.deepcopy(hop["receipt"])
    big["payload"]["n"] = 2**60
    proto = big["jws"].split(".")[0]
    d = keypair["d"]
    sk = Ed25519PrivateKey.from_private_bytes(base64.urlsafe_b64decode(d + "=" * (-len(d) % 4)))
    sig = sk.sign(proto.encode("ascii") + b"." + canonicalize(big["payload"]))
    big["jws"] = f"{proto}..{base64.urlsafe_b64encode(sig).rstrip(b'=').decode()}"
    out = asyncio.run(mint_chain(private_jwk=keypair, kid="mcp-test-key-1",
                                 hop_envelopes=[hop["receipt"], big]))
    assert out.get("error_class") == "schema", out
    assert "the limit is 2^53 - 1" in out["errors"][0]


def test_a_malformed_private_key_is_not_reported_as_a_signer_refusal(server, keypair):
    """Only sign_jose_envelope's own limits become a schema error with the
    reason; a private key that cannot be imported is classified as before."""
    mint = _tool(server, "mint_meaning_receipt")
    bad_key = dict(keypair, d="abc")
    out = asyncio.run(mint(
        private_jwk=bad_key, kid="mcp-test-key-1", corpus_id="c", transform="t",
        loss_definition="d", losses=[0.1, 0.2, 0.15, 0.05] * 8,
        scorer_name="s", scorer_version="1", method="hoeffding",
    ))
    assert out.get("error_class") == "internal", out
