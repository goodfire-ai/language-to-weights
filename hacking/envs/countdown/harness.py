"""Harness that runs the Countdown tool loop (runner.py) as a program inside the runtime."""

import hashlib
import io
import zipfile
from pathlib import Path

import verifiers.v1 as vf

from countdown.taskset import audit_path, input_path


def runtime_bundle() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name in ("__init__.py", "core.py", "runner.py"):
            # Fixed timestamps make this runtime source archive reproducible.
            info = zipfile.ZipInfo(f"countdown/{name}", date_time=(1980, 1, 1, 0, 0, 0))
            content = b"" if name == "__init__.py" else Path(__file__).with_name(name).read_bytes()
            archive.writestr(info, content)
    return buffer.getvalue()


BUNDLE = runtime_bundle()
BUNDLE_PATH = f".countdown-runtime-{hashlib.sha256(BUNDLE).hexdigest()}.zip"
PROGRAM = f"""# /// script
# requires-python = ">=3.12"
# dependencies = ["openai==2.54.0"]
# ///
import sys
import asyncio
sys.path.insert(0, {BUNDLE_PATH!r})
from countdown.runner import main
asyncio.run(main())
"""


class CountdownHarness(vf.Harness[vf.HarnessConfig]):
    APPENDS_SYSTEM_PROMPT = True
    EXECUTES_CODE = False
    NEEDS_CONTAINER = False

    async def setup(self, runtime: vf.Runtime) -> None:
        await runtime.write(BUNDLE_PATH, BUNDLE)
        await runtime.prepare_uv_script(PROGRAM, self.config.resolved_env)

    async def launch(
        self,
        ctx: vf.ModelContext,
        trace: vf.Trace,
        runtime: vf.Runtime,
        endpoint: str,
        secret: str,
        mcp_urls: dict[str, str],
        data: vf.TaskData,
    ) -> vf.ProgramResult:
        program = await runtime.prepare_uv_script(PROGRAM, self.config.resolved_env)
        return await runtime.run_program(
            [
                *program,
                f"--base-url={endpoint}",
                f"--api-key={secret}",
                f"--model={ctx.model}",
                f"--input={input_path(trace)}",
                f"--audit={audit_path(trace)}",
            ],
            self.config.resolved_env,
        )
