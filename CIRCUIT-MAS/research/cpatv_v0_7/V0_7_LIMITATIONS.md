# CIRCUIT-MAS v0.7 — Known Limitations

1. **No Live External Verifier Execution**: `VERIFY` / `VERIFICATION_PLANNED` indicates allocation only; external verifier execution and post-verification posterior updates are not wired in v0.7.
2. **No Live External LLM Calls**: Agent turns use deterministic `MockAgentAdapter`; external providers remain gated behind `OptInExternalProviderStub`.
3. **In-Memory Session State**: Logs and graphs are session-only and non-persistent.
4. **Browser Visual Inspection**: Chrome remote debugging (`DevToolsActivePort`) was unavailable in this environment, so WebGL rendering was not visually inspected via browser screenshots.
5. **Epistemic Caveats**: Graph connectivity does not prove causal influence; `NO_SHARED_ORIGIN_OBSERVED` does not prove statistical independence.
