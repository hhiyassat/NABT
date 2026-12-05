.PHONY: agent-runtime-check agent-runtime-live

agent-runtime-check:
	PYTHONPATH=src:. $(PYTHON) -m unittest discover -s tests -p 'test_agent_*.py' -v
	$(PYTHON) -m tools.agent_runtime --output $(EVIDENCE_DIR)/agent-catalog.json catalog

agent-runtime-live: io-gateway-build
	PYTHONPATH=src:. NABT_AGENT_LIVE_TESTS=1 $(PYTHON) -m unittest tests.test_agent_gateway_client -v
	$(PYTHON) -m tools.agent_runtime check --directory $(EVIDENCE_DIR)/agent-operations
