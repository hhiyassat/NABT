"""Bounded external client of the sole NABT run/verify admission boundary.

The host chooses this checkout and resource limits. Model/tool payloads cannot
choose executables, environment variables or verification implementations.
ADMITTED describes independent I/O replay only; owner DEFER/CONFLICT and every
remaining semantic obligation stay in the unchanged result envelope.
"""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[2]
REQUEST_SCHEMA = "nabt.io.request.v1"
RESULT_SCHEMA = "nabt.io.result.v1"
CLIENT_SCHEMA = "nabt.agent.gateway-execution.v1"
MAX_REQUEST_BYTES = 2 * 1024 * 1024
MAX_OUTPUT_BYTES = 32 * 1024 * 1024


def _wire(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _load(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result

    def constant(value):
        raise ValueError("Nonfinite JSON number: " + value)

    def number(value):
        parsed = float(value)
        if not math.isfinite(parsed):
            raise ValueError("Nonfinite JSON number: " + value)
        return parsed

    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant, parse_float=number)


def make_request(operation, arguments):
    """Build and validate the existing NTP envelope; add no authority fields."""
    from tools.grammar_catalog.gateway import validate_request
    from tools.grammar_catalog.ntp import request

    return validate_request(request(operation, deepcopy(arguments)))


class GatewayClientError(RuntimeError):
    def __init__(self, code, diagnostics=None):
        self.code = code
        self.diagnostics = diagnostics or {}
        super().__init__(code)


class GatewayClient:
    """Host-owned subprocess adapter. This is not an OS security sandbox."""

    def __init__(self, repository_root=None, *, timeout_seconds=240,
                 max_output_bytes=MAX_OUTPUT_BYTES):
        root = Path(repository_root or ROOT).resolve()
        # A caller with Python import access can alter the checkout; this guard
        # prevents accidental binding to another application, not local tampering.
        if root != ROOT:
            raise ValueError("Gateway client must use its installed NABT checkout")
        if (type(timeout_seconds) not in (int, float) or not math.isfinite(timeout_seconds)
                or not 0 < timeout_seconds <= 600):
            raise ValueError("Invalid host gateway timeout")
        if type(max_output_bytes) is not int or not 1024 <= max_output_bytes <= 64 * 1024 * 1024:
            raise ValueError("Invalid host gateway output budget")
        self.root = root
        self.timeout_seconds = timeout_seconds
        self.max_output_bytes = max_output_bytes

    def _invoke(self, action, directory, *, request_path=None, receipt_path=None):
        """Only fixed gateway commands; never interpolate a model shell string."""
        from tools.repo_agent.manager import environment

        if action not in ("catalog", "run", "verify"):
            raise ValueError("Unknown fixed gateway command")
        output = directory / (action + ".json")
        stdout_path = directory / (action + ".stdout")
        stderr_path = directory / (action + ".stderr")
        argv = [sys.executable, "-m", "tools.grammar_catalog", "gateway", action,
                "--output", str(output)]
        if request_path is not None:
            argv.extend(("--request", str(request_path)))
        if receipt_path is not None:
            argv.extend(("--receipt", str(receipt_path)))
        env = environment(self.root)
        env["PYTHONNOUSERSITE"] = "1"
        started = time.monotonic()
        process, state, returncode = None, "RUNNING", None
        with stdout_path.open("xb") as stdout, stderr_path.open("xb") as stderr:
            try:
                process = subprocess.Popen(argv, cwd=self.root, env=env,
                    stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                    start_new_session=True)
                while process.poll() is None:
                    if time.monotonic() - started >= self.timeout_seconds:
                        state = "TIMEOUT"
                        break
                    if sum(p.stat().st_size for p in (output, stdout_path, stderr_path)
                           if p.exists()) > self.max_output_bytes:
                        state = "OUTPUT_LIMIT"
                        break
                    time.sleep(0.02)
            except OSError as error:
                state = "UNAVAILABLE"
                stderr.write((type(error).__name__ + ": gateway process unavailable\n").encode())
            finally:
                if process is not None:
                    # Reuse the repository agent's process-group discipline.
                    # Terminate descendants even if the CLI leader has exited.
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    returncode = process.wait()
        sizes = {p.name: p.stat().st_size for p in (output, stdout_path, stderr_path) if p.exists()}
        if sum(sizes.values()) > self.max_output_bytes:
            state = "OUTPUT_LIMIT"
        if state == "RUNNING":
            state = "TIMEOUT" if time.monotonic() - started >= self.timeout_seconds else "FINISHED"
        diagnostic = {"action": action, "process_status": state, "returncode": returncode,
                      "elapsed_seconds": round(time.monotonic() - started, 4), "output_bytes": sizes}
        for name, path in (("stdout", stdout_path), ("stderr", stderr_path)):
            with path.open("rb") as stream:
                data = stream.read(4096)
            if data:
                diagnostic[name] = data.decode("utf-8", "replace")
                diagnostic[name + "_truncated"] = path.stat().st_size > len(data)
        if state != "FINISHED":
            return {"state": state, "document": None, "diagnostics": diagnostic}
        document = None
        try:
            if output.is_file():
                with output.open("rb") as stream:
                    document = _load(stream.read(self.max_output_bytes + 1))
            elif returncode != 0 and stdout_path.stat().st_size <= 16384:
                document = _load(stdout_path.read_bytes())
        except (ValueError, UnicodeError, RecursionError):
            diagnostic["output_error"] = "MALFORMED_GATEWAY_JSON"
        return {"state": state, "document": document, "diagnostics": diagnostic}

    def catalog(self):
        """Read the official derived catalogue; listing is not test execution."""
        with tempfile.TemporaryDirectory(prefix="nabt-agent-catalog-") as name:
            response = self._invoke("catalog", Path(name))
        result = response["document"]
        if (response["state"] != "FINISHED" or response["diagnostics"]["returncode"] != 0
                or type(result) is not dict or result.get("schema") != "nabt.io.catalog.v1"):
            raise GatewayClientError("GATEWAY_CATALOG_UNAVAILABLE", response["diagnostics"])
        return result

    def _answer(self, status, *, result=None, verification=None, residuals=(), diagnostics=None):
        return {"schema": CLIENT_SCHEMA, "status": status, "result": result,
                "verification": verification, "residuals": list(residuals),
                "diagnostics": diagnostics or {}, "semantic_rank_promoted": False,
                "admission_scope": "INDEPENDENT_GATEWAY_REPLAY_ONLY",
                "owner_result_is_unchanged": result is not None}

    def run(self, request):
        """Execute then independently replay. Never admit a partial/raw result."""
        from tools.grammar_catalog.gateway import validate_request
        from tools.evidence_lifecycle_v1 import ResourceLimit

        try:
            retained = validate_request(deepcopy(request))
            raw = _wire(retained)
            if len(raw) > MAX_REQUEST_BYTES:
                raise ValueError("Gateway request exceeds byte budget")
        except (ResourceLimit, MemoryError) as error:
            return self._answer("DEFER", residuals=[{"code": "REQUEST_RESOURCE_LIMIT", "detail": str(error)}])
        except (ValueError, TypeError, KeyError, RecursionError, UnicodeError) as error:
            return self._answer("BLOCK", residuals=[{"code": "INVALID_GATEWAY_REQUEST", "detail": str(error)}])
        diagnostics = {"request_sha256": sha256(raw).hexdigest(), "commands": []}
        with tempfile.TemporaryDirectory(prefix="nabt-agent-gateway-") as name:
            directory = Path(name)
            request_path = directory / "request.json"
            request_path.write_bytes(raw)
            response = self._invoke("run", directory, request_path=request_path)
            diagnostics["commands"].append(response["diagnostics"])
            report = response["document"]
            if response["state"] != "FINISHED":
                return self._answer("DEFER", residuals=[{"code": "GATEWAY_" + response["state"]}], diagnostics=diagnostics)
            if type(report) is not dict or report.get("schema") != RESULT_SCHEMA:
                code = report.get("status", "MISSING_GATEWAY_RESULT") if type(report) is dict else "MISSING_GATEWAY_RESULT"
                return self._answer("DEFER", residuals=[{"code": code, "scope": "GATEWAY_PROCESS"}], diagnostics=diagnostics)
            if report.get("status") != "EXECUTED":
                # Keep the full nonadmitted envelope for diagnosis without
                # exposing it through the admitted result slot.
                return self._answer("DEFER", residuals=[{"code": "GATEWAY_NOT_EXECUTED", "candidate": report}], diagnostics=diagnostics)
            if response["diagnostics"]["returncode"] != 0:
                return self._answer("DEFER", residuals=[{"code": "GATEWAY_NONZERO_EXIT"}], diagnostics=diagnostics)
            return self._replay(raw, report, directory, diagnostics)

    def _replay(self, raw, report, directory, diagnostics):
        # The verification request comes from retained caller input, never from
        # the potentially altered report's request field.
        verify_request = directory / "independent-request.json"
        verify_request.write_bytes(raw)
        receipt_path = directory / "candidate.json"
        receipt_path.write_bytes(_wire(report))
        replay = self._invoke("verify", directory, request_path=verify_request,
                              receipt_path=receipt_path)
        diagnostics["commands"].append(replay["diagnostics"])
        verification = replay["document"]
        if replay["state"] != "FINISHED":
            return self._answer("DEFER", residuals=[{"code": "VERIFICATION_" + replay["state"]}], diagnostics=diagnostics)
        if (type(verification) is dict and verification.get("valid") is False
                and verification.get("status") in ("RESOURCE_LIMIT", "NOT_EXECUTED")):
            return self._answer("DEFER", verification=verification,
                residuals=[{"code": "VERIFICATION_" + verification["status"]}], diagnostics=diagnostics)
        if (replay["diagnostics"]["returncode"] != 0 or type(verification) is not dict
                or verification.get("valid") is not True
                or verification.get("status") != "VERIFIED_IO_REPLAY"
                or verification.get("semantic_rank_promoted") is not False):
            return self._answer("BLOCK", verification=verification,
                residuals=[{"code": "GATEWAY_ADMISSION_FAILED"}], diagnostics=diagnostics)
        return self._answer("ADMITTED", result=report, verification=verification,
                            diagnostics=diagnostics)

    def verify(self, request, receipt):
        """Fresh owner replay for a retained receipt and independent request."""
        from tools.grammar_catalog.gateway import validate_request
        from tools.evidence_lifecycle_v1 import ResourceLimit

        try:
            raw = _wire(validate_request(deepcopy(request)))
            report = deepcopy(receipt)
            if (type(report) is not dict or report.get("schema") != RESULT_SCHEMA
                    or report.get("status") != "EXECUTED"):
                raise ValueError("Only complete gateway results can be replayed")
            if len(_wire(report)) > self.max_output_bytes:
                return self._answer("DEFER", residuals=[{"code": "RECEIPT_RESOURCE_LIMIT"}])
        except (ResourceLimit, MemoryError) as error:
            return self._answer("DEFER", residuals=[{"code": "REQUEST_RESOURCE_LIMIT", "detail": str(error)}])
        except (ValueError, TypeError, KeyError, RecursionError, UnicodeError) as error:
            return self._answer("BLOCK", residuals=[{"code": "INVALID_REPLAY_INPUT", "detail": str(error)}])
        diagnostics = {"request_sha256": sha256(raw).hexdigest(), "commands": []}
        with tempfile.TemporaryDirectory(prefix="nabt-agent-replay-") as name:
            return self._replay(raw, report, Path(name), diagnostics)

