"""Open the local pilot through an existing authorized Quest ADB transport."""
import argparse
import http.client
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


PORT = 8717
VERSION = "pilot-5"
URL = f"http://127.0.0.1:{PORT}/"
ENDPOINT = f"tcp:{PORT}"
HERE = Path(__file__).resolve().parents[1]


def status():
    """No proxy, redirects or requests to anything other than our loopback port."""
    conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=3)
    try:
        conn.request("GET", "/status")
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"HTTP {response.status}")
        data = json.loads(response.read(65536))
        if not isinstance(data, dict) or data.get("version") != VERSION:
            raise ValueError("服务版本不匹配")
        return data
    except ConnectionRefusedError:
        return None
    except (OSError, http.client.HTTPException, ValueError) as e:
        raise RuntimeError(
            f"本机 {PORT} 端口冲突或服务无响应（{e}）。请先检查旧服务窗口。"
            "本次未接管已有服务。"
        ) from e
    finally:
        conn.close()


def ready():
    return status() is not None


def find_adb(explicit=None):
    if explicit:
        path = shutil.which(explicit)
        if path:
            return path
        raise RuntimeError("--adb 指定的程序不存在。")
    for file in (shutil.which("adb"), Path(os.getenv("LOCALAPPDATA","."))/"Android/Sdk/platform-tools/adb.exe",
                 Path("C:/Program Files/O+Connect/daemon/bin/adb.exe")):
        if file and Path(file).is_file():
            return str(file)
    raise RuntimeError("没有找到 adb。请用 --adb 指定 Android Platform Tools 或 MVDH 使用的 adb。")


def quest_rows(text):
    for line in text.splitlines():
        fields = line.split()
        if len(fields) < 3 or fields[1] != "device" or fields[0].startswith("emulator-"):
            continue
        for word in fields[2:]:
            if word.lower().startswith(("model:quest", "model:meta_quest")):
                yield fields[0], word[6:]
                break


def headsets(text, serial=None):
    """Require exact explicitly selected wireless transport, including mDNS names."""
    choices = []
    for key, _ in quest_rows(text):
        if serial is not None:
            if key == serial:
                choices.append(key)
        elif ":" not in key and "._adb" not in key.lower() and not key.lower().startswith("adb-"):
            choices.append(key)
    if len(choices) > 1:
        raise RuntimeError("发现多个 Quest。用 --list 查看，再用 --serial 指定其中一台。")
    return choices


def run_adb(adb, *args):
    proc = subprocess.run([adb, *args], capture_output=True, text=True, errors="replace", timeout=10)
    result = (proc.stdout + "\n" + proc.stderr).strip()
    if proc.returncode:
        raise RuntimeError(result or f"adb 退出码 {proc.returncode}")
    return result


def wait_device(adb, serial):
    if not serial:
        print("等待 USB Quest。请在头显允许调试。按 Ctrl+C 可取消。", flush=True)
    deadline = time.monotonic()+240
    while True:
        text = run_adb(adb, "devices", "-l")
        found = headsets(text, serial)
        if found:
            return found[0]
        if serial:
            raise RuntimeError("指定的 Quest 未处于 device 状态。请先连接，再用 --list 核对完整串号。")
        if time.monotonic() >= deadline:
            raise RuntimeError("4 分钟内未发现已授权的 USB Quest。请检查数据线、调试权限后重试。")
        time.sleep(2)


def ensure_service(minutes):
    """Return only the child we started. Never signal a service owned by someone else."""
    if ready():
        return None
    proc = subprocess.Popen([sys.executable, "-B", "-u", "-m", "quest_s5_lab.usb_xr",
                             "--port", str(PORT), "--minutes", str(minutes)], cwd=HERE)
    try:
        deadline = time.monotonic()+40
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"服务未启动。请检查 {PORT} 端口和上方 Python 报错。")
            if ready():
                return proc
            time.sleep(.2)
        raise RuntimeError("40 秒内仿真服务未就绪。请检查 Python 和 OpenGL 环境。")
    except BaseException:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5)
        raise


def connect(adb, serial, open_page=None):
    """Idempotent reverse mapping. An occupied device port is never replaced."""
    current = status()
    if current is None:
        raise RuntimeError("本机仿真服务已退出。请重新启动。")
    target = (adb, "-s", serial)
    mappings = run_adb(*target, "reverse", "--list")
    for line in mappings.splitlines():
        row = line.split()
        if len(row) >= 2 and row[-2] == ENDPOINT:
            if row[-1] != ENDPOINT:
                raise RuntimeError(f"Quest 上 {ENDPOINT} 已有其他映射，本次保留原映射并停止。")
            break
    else:
        run_adb(*target, "reverse", "--no-rebind", ENDPOINT, ENDPOINT)
    # Allow re-running the launcher to repair a dropped transport without
    # opening extra browser tabs or interrupting a live XR session.
    if open_page is None:
        open_page = not current.get("fresh") and not current.get("opened")
    if open_page:
        try:
            output = run_adb(*target, "shell", "am", "start", "-a", "android.intent.action.VIEW",
                             "-d", URL, "com.oculus.browser")
            if "error" in output.lower() or "exception" in output.lower():
                print("浏览器未自动打开。请在 Quest 浏览器输入 " + URL)
        except (RuntimeError, subprocess.SubprocessError):
            print("转发已建立。请在 Quest 浏览器手动打开 " + URL)
    else:
        print("转发已就绪。优先使用已打开的页面。若已关闭，请在 Quest 浏览器打开 " + URL)
    print("请在网页选择试操模式。退出 XR 后可在同一页再次进入。", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adb", help="path to the adb executable used by MVDH")
    parser.add_argument("--list", action="store_true", help="show Quest entries already in adb devices -l")
    parser.add_argument("--serial", help="exact authorized USB or Wi-Fi serial, e.g. IP:port from --list")
    parser.add_argument("--minutes", type=int, default=180, help="lifetime of a newly started service")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--open", dest="open_page", action="store_true", help="open the URL again")
    group.add_argument("--no-open", dest="open_page", action="store_false", help="set up forwarding only")
    parser.set_defaults(open_page=None)
    args = parser.parse_args()
    if args.minutes <= 0 or args.serial == "":
        parser.error("--minutes 应为正整数，--serial 不能为空。")
    adb = find_adb(args.adb)
    if args.list:
        rows = list(quest_rows(run_adb(adb, "devices", "-l")))
        if not rows:
            print("没有已授权的在线 Quest。")
        for serial, model in rows:
            print(serial, model)
        return
    ready()  # reject a version conflict before selecting or touching a device
    serial = wait_device(adb, args.serial)
    child = ensure_service(args.minutes)
    try:
        connect(adb, serial, args.open_page)
        if child:
            print(f"本窗口运行本机服务，最长 {args.minutes} 分钟。请保留窗口，Ctrl+C 停止。", flush=True)
            if child.wait():
                raise RuntimeError("仿真服务意外退出。请查看上方错误。")
        else:
            print("已复用运行中的服务，时限沿用原窗口。原窗口请保持打开。", flush=True)
    finally:
        if child and child.poll() is None:
            child.terminate()
            child.wait(timeout=5)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, subprocess.SubprocessError) as error:
        sys.exit(str(error))
    except KeyboardInterrupt:
        pass
