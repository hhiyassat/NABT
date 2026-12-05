# Public check entry; historical Makefile remains unchanged for frozen replays.
.DEFAULT_GOAL := check
.NOTPARALLEL: check
include Makefile
include integrations/grammar_catalog.mk
include integrations/io_gateway.mk
include integrations/opencyc_slice.mk
include integrations/mashru_transfer.mk
include integrations/agent_runtime.mk
