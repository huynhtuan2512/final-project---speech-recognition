"""Capture and exercise the real local Streamlit app using Chromium CDP."""
import asyncio
import base64
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from urllib.request import urlopen

from websockets.asyncio.client import connect

from speechlab.ui.studio import PAGES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"results/bt4-m7/screenshots"
URL = "http://127.0.0.1:8517/"


class Browser:
    def __init__(self, socket):
        self.socket = socket
        self.number = 0
        self.remote = set()

    async def call(self, method, **params):
        self.number += 1
        await self.socket.send(json.dumps(dict(id=self.number, method=method, params=params)))
        while True:
            result = json.loads(await asyncio.wait_for(self.socket.recv(), timeout=40))
            if result.get("method") == "Network.requestWillBeSent":
                url = result["params"]["request"]["url"]
                if url.startswith(("http:", "https:")) and not url.startswith(URL):
                    self.remote.add(url)
            if result.get("id") == self.number:
                if "error" in result:
                    raise RuntimeError(result)
                return result["result"]

    async def js(self, expression):
        result = await self.call("Runtime.evaluate", expression=expression, returnByValue=True)
        if "exceptionDetails" in result:
            raise RuntimeError(result)
        return result["result"].get("value")

    async def wait(self, expression, timeout=35):
        end = time.monotonic()+timeout
        while time.monotonic() < end:
            if await self.js(expression):
                return
            await asyncio.sleep(.25)
        raise AssertionError((expression, (await self.js("document.body.innerText")).splitlines()[:40]))

    async def click_at(self, bounds):
        for event in ("mousePressed", "mouseReleased"):
            await self.call("Input.dispatchMouseEvent", type=event, button="left",
                            clickCount=1, **bounds)

    async def button(self, label):
        element = f'[...document.querySelectorAll("button")].find(x=>x.innerText.trim()==={json.dumps(label)} && !x.disabled)'
        await self.wait(element+"!==undefined")
        bounds = await self.js(f"""(() => {{
          const button = {element};
          button.scrollIntoView({{block:'center'}});
          const rect = button.getBoundingClientRect();
          return {{x: rect.left+rect.width/2, y: rect.top+rect.height/2}};
        }})()""")
        await self.click_at(bounds)

    async def radio(self, label):
        script = ('[...document.querySelectorAll("label")].find(x=>x.innerText.trim()==='
                  + json.dumps(label)+')')
        await self.wait(script+"!==undefined")
        await self.js(script+".click()")

    async def select(self, index, label):
        bounds = await self.js(f"""(() => {{
          const wrapper = document.querySelectorAll('[data-testid="stSelectbox"]')[{index}];
          const control = wrapper.querySelector('[role="combobox"]') || wrapper;
          const rect = control.getBoundingClientRect();
          return {{x: rect.right-18, y: rect.bottom-18}};
        }})()""")
        await self.click_at(bounds)
        option = ('[...document.querySelectorAll(\'[role="option"]\')].find(x=>x.innerText.trim()==='
                  + json.dumps(label)+')')
        await self.wait(option+"!==undefined")
        await self.js(option+".click()")

    async def upload(self):
        document = await self.call("DOM.getDocument")
        node = await self.call("DOM.querySelector", nodeId=document["root"]["nodeId"],
                               selector='input[type="file"]')
        await self.call("DOM.setFileInputFiles", nodeId=node["nodeId"],
                        files=[str(ROOT/"data/Dataset_NhanDangTuRoiRac/train/A/A01.wav")])
        await self.wait('document.body.innerText.includes("A01.wav")')

    async def capture(self, name):
        await self.wait('![...document.querySelectorAll("button")].some(x=>x.innerText.trim()==="Stop")')
        await asyncio.sleep(.8)
        errors = await self.js('Array.from(document.querySelectorAll(\'[data-testid="stException"], [data-testid="stAlert"][kind="error"]\'), e=>e.innerText)')
        assert not errors, errors
        data = await self.call("Page.captureScreenshot", format="png")
        (OUT/f"{name}.png").write_bytes(base64.b64decode(data["data"]))


async def session(port):
    with urlopen(f"http://127.0.0.1:{port}/json/list", timeout=5) as response:
        tab = next(x for x in json.load(response) if x["type"] == "page")
    socket = await connect(tab["webSocketDebuggerUrl"], max_size=20*1024*1024,
                           compression=None, proxy=None)
    browser = Browser(socket)
    await browser.call("Network.enable")
    await browser.call("Page.enable")
    await browser.call("Emulation.setDeviceMetricsOverride", width=1440, height=1100,
                       deviceScaleFactor=1, mobile=False)
    await browser.call("Page.navigate", url=URL)
    for index, page in enumerate(PAGES, 1):
        if index > 1:
            await browser.radio(page)
        title = "SpeechLab BT4" if index == 1 else page
        await browser.wait('Array.from(document.querySelectorAll("main h1,[data-testid=stMain] h1")).some(x=>x.innerText==='
                           +json.dumps(title)+')')
        if page == "Signal Processing Studio":
            await browser.wait('document.body.innerText.includes("STE thô") && document.body.innerText.includes("Optimized")')
        if page == "Word Recognition":
            await browser.upload()
            await asyncio.sleep(1)
            await browser.button("Nhận dạng")
            await browser.wait('document.body.innerText.includes("Viterbi") && document.body.innerText.includes("bt4-optimized")')
            await browser.capture("07-word-recognition")
            await browser.select(0, "Baseline")
            await browser.wait('document.body.innerText.includes("bt4-final")')
            await browser.button("Nhận dạng")
            await browser.wait('document.body.innerText.includes("Viterbi")')
            await browser.capture("07-word-recognition-baseline")
            await browser.select(0, "Optimized")
            continue
        if page == "Evaluation":
            await browser.wait('Array.from(document.querySelectorAll("input")).some(x=>x.value==="data/validation-A-D")')
        if page == "Exam Mode":
            await browser.wait('document.body.innerText.includes("Compatibility · Compatible")')
            assert not await browser.js('Array.from(document.querySelectorAll("input")).some(x=>x.value==="data/validation-A-D")')
        if page == "Export":
            runs = ROOT/"results/bt4-m7/runs"
            candidate = next(p.name for p in sorted(runs.glob("validation-*")) if (p/"report.zip").is_file())
            await browser.select(1, candidate)
            await browser.wait('document.body.innerText.includes("Tải ZIP kết quả")')
        await browser.capture(f'{index:02}-{page.lower().replace(" ","-")}')
    assert not browser.remote, browser.remote
    print(json.dumps({"pages": len(PAGES), "wav_upload_both_bundles": True, "exam_path_reset": True,
                      "selected_export": True, "remote_page_requests": list(browser.remote)}))
    await socket.close()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT.parent, ignore_cleanup_errors=True) as temp:
        profile = Path(temp)
        args = [sys.argv[1], "--headless=new", "--disable-gpu", "--in-process-gpu",
                "--disable-background-networking",
                "--no-first-run", "--no-default-browser-check", "--remote-debugging-port=0",
                "--proxy-server=http://127.0.0.1:9", f"--user-data-dir={profile}", "about:blank"]
        if "--restricted-local-runner" in sys.argv[2:]:
            args.insert(1, "--no-sandbox")
        with (OUT.parent/"chromium.log").open("wb") as log:
            proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=log,
                                    creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            marker = profile/"DevToolsActivePort"
            for _ in range(100):
                if marker.is_file():
                    break
                if proc.poll() is not None:
                    raise RuntimeError(f"Chromium exited with {proc.returncode}")
                time.sleep(.1)
            port = int(marker.read_text().splitlines()[0])
            asyncio.run(session(port))
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=10)


if __name__ == "__main__":
    main()
