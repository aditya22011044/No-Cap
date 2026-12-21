"""End-to-end acceptance tests for the unified verification engine.

These mirror the mandatory acceptance tests in the master prompt (§39). Tests
that require trained artifacts or foundation weights are documented as manual
tests in ``docs/ACCEPTANCE_TESTS.md``; the automated tests here assert the
*degraded-mode* contract that must hold when those artifacts are absent:

* no verdict, evidence, mask or metric is ever fabricated;
* missing capabilities are reported explicitly (never silently ignored);
* media evidence never leaks across unrelated analyses;
* the backend exposes a real endpoint for every analysis action;
* constructing the engine never triggers training or downloads.
"""
