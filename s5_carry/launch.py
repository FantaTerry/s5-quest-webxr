"""Local-only launcher. USB mapping is opt-in via --quest."""
import argparse
import http.client
import json
from pathlib import Path
import subprocess
import sys
import time
import webbrowser

from quest_s5_lab.connect_usb import find_adb, run_adb, wait_device

PORT = 8727
URL = f"http://127.0.0.1:{PORT}/"


def status():
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=3)
    try:
        conn.request("GET", "/status")
        result = json.loads(conn.getresponse().read(65536))
        if result.get("version") != "carry-1":
            raise RuntimeError("端口 8727 正被其他程序占用。未接管原服务。")
        return result
    except ConnectionRefusedError:
        return None
    finally:
        conn.close()


def serve(no_pad_sensing=False):
    existing=status()
    if existing is not None:
        if existing.get("pad_sensing") != (not no_pad_sensing):
            raise RuntimeError("现有服务的指垫反馈设置不同，请先在原窗口结束服务。")
        return None
    child = subprocess.Popen([sys.executable, "-X", "utf8", "-B", "-u", "-m", "s5_carry.usb_xr",
                              "--port", str(PORT), *(["--no-pad-sensing"] if no_pad_sensing else [])],
                             cwd=Path(__file__).resolve().parents[1])
    try:
        deadline = time.monotonic() + 45
        while child.poll() is None and time.monotonic() < deadline:
            if status() is not None:
                return child
            time.sleep(.25)
        raise RuntimeError("仿真未就绪，请检查 Python 依赖和 OpenGL。")
    except BaseException:
        if child.poll() is None:
            child.terminate()
            child.wait(timeout=5)
        raise


def connect_quest():
    adb = find_adb(None)
    serial = wait_device(adb, None)
    prefix = adb, "-s", serial
    tcp = f"tcp:{PORT}"
    for line in run_adb(*prefix, "reverse", "--list").splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[-2] == tcp:
            if fields[-1] != tcp:
                raise RuntimeError("Quest 上的端口已被其他映射占用，未覆盖。")
            break
    else:
        run_adb(*prefix, "reverse", "--no-rebind", tcp, tcp)
    print("请在 Quest 浏览器打开 " + URL)
    run_adb(*prefix, "shell", "am", "start", "-a", "android.intent.action.VIEW",
            "-d", URL, "com.oculus.browser")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quest", action="store_true", help="use an already authorised USB Quest")
    parser.add_argument("--no-open", action="store_true", help="do not open a browser or connect USB")
    parser.add_argument("--no-pad-sensing",action="store_true",help="withhold simulated pad feedback")
    args = parser.parse_args()
    child = serve(args.no_pad_sensing)
    try:
        print("仅本机 MuJoCo 仿真  " + URL, flush=True)
        if not args.no_open:
            if status().get("fresh"):
                print("已有试操会话，未接管。")
            elif args.quest:
                connect_quest()
            else:
                webbrowser.open(URL)
        if child:
            print("保留本窗口，Ctrl+C 结束服务。", flush=True)
            child.wait()
        else:
            print("已复用本机双臂搬运服务。")
    finally:
        if child and child.poll() is None:
            child.terminate()
            child.wait(timeout=5)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))
