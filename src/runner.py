"""
TRNSYS 批量仿真执行器
使用子进程启动 TRNSYS，后台线程自动关闭弹窗
"""
import os
import subprocess
import time
import threading
import ctypes
import logging

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import TRNSYS_EXE, TRNSYS_EXE_DIR, WORKSPACE_DIR, ensure_dirs


# Windows API 常量
WM_CLOSE = 0x0010
BM_CLICK = 0x00F5
MB_OK = 0
MB_OKCANCEL = 1


def _find_and_close_dialog(timeout_event: threading.Event, pid: int):
    """
    后台线程：持续监控并自动关闭 TRNSYS 弹出的对话框
    """
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32

    while not timeout_event.is_set():
        time.sleep(0.5)

        # 枚举所有顶层窗口，找到属于 TRNSYS 进程的弹窗
        def enum_callback(hwnd, _):
            # 获取窗口所属进程
            window_pid = ctypes.c_ulong()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(window_pid))

            if window_pid.value != pid:
                return True

            # 获取窗口标题
            length = user32.GetWindowTextLengthW(hwnd)
            if length == 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value

            # 检测 TRNSYS 完成弹窗（标题包含 "TRNSYS" 或 "finished" 或 "Information"）
            title_lower = title.lower()
            if any(kw in title_lower for kw in ["trnsys", "finished", "information", "error", "warning"]):
                # 尝试发送 WM_CLOSE
                user32.PostMessageW(hwnd, WM_CLOSE, 0, 0)

                # 也尝试找到并点击 "确定" / "OK" 按钮
                def enum_child_callback(child_hwnd, _):
                    # 获取按钮文字
                    btn_len = user32.GetWindowTextLengthW(child_hwnd)
                    if btn_len > 0:
                        btn_buf = ctypes.create_unicode_buffer(btn_len + 1)
                        user32.GetWindowTextW(child_hwnd, btn_buf, btn_len + 1)
                        btn_text = btn_buf.value.lower()
                        if btn_text in ["ok", "确定", "&ok", "是(&y)", "yes"]:
                            user32.PostMessageW(child_hwnd, BM_CLICK, 0, 0)
                    return True

                child_proc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_ulong, ctypes.c_ulong)(enum_child_callback)
                user32.EnumChildWindows(hwnd, child_proc, 0)

            return True

        proc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_ulong, ctypes.c_ulong)(enum_callback)
        user32.EnumWindows(proc, 0)


def run_single_trnsys(dck_path: str, timeout: int = 300) -> dict:
    """
    运行单个 TRNSYS 仿真，自动关闭弹窗

    Returns:
        dict: {"status": "success"/"failed"/"timeout", "log": str, "time": float}
    """
    dck_dir = os.path.dirname(dck_path)
    dck_name = os.path.basename(dck_path)
    log_path = os.path.join(dck_dir, os.path.splitext(dck_name)[0] + ".log")

    start_time = time.time()

    try:
        # 启动 TRNSYS 进程（不用 capture_output，因为会阻塞）
        proc = subprocess.Popen(
            [TRNSYS_EXE, dck_path],
            cwd=dck_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )

        # 启动后台线程自动关闭弹窗
        timeout_event = threading.Event()
        closer_thread = threading.Thread(
            target=_find_and_close_dialog,
            args=(timeout_event, proc.pid),
            daemon=True,
        )
        closer_thread.start()

        # 等待进程完成或超时
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

        # 通知关闭线程停止
        timeout_event.set()
        closer_thread.join(timeout=2)

        elapsed = time.time() - start_time

        # 检查 log 文件中是否有 Fatal Error
        if os.path.exists(log_path):
            with open(log_path, "r", encoding="gbk", errors="replace") as f:
                log_content = f.read()
            if "Fatal" in log_content or "fatal" in log_content:
                return {"status": "failed", "log": log_content, "time": elapsed}

        if proc.returncode != 0 and proc.returncode is not None:
            # 即使返回码非0，如果有输出文件也算成功
            has_output = os.path.isdir(dck_dir) and any(
                f.endswith(".xls") and os.path.getsize(os.path.join(dck_dir, f)) > 100
                for f in os.listdir(dck_dir)
                if f.endswith(".xls")
            )
            if has_output:
                return {"status": "success", "log": "", "time": elapsed}
            return {
                "status": "failed",
                "log": f"Return code: {proc.returncode}",
                "time": elapsed,
            }

        return {"status": "success", "log": "", "time": elapsed}

    except Exception as e:
        elapsed = time.time() - start_time
        return {"status": "failed", "log": str(e), "time": elapsed}


def run_batch(dck_paths: list, timeout: int = 300, skip_existing: bool = True, logger=None) -> list:
    """批量运行 TRNSYS 仿真"""
    if logger is None:
        logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        logger = logging.getLogger("runner")

    logger.info("TRNSYS 批量仿真: %d 个样本, 超时=%ds", len(dck_paths), timeout)

    results = []
    success_count = 0
    fail_count = 0
    skip_count = 0

    for i, dck_path in enumerate(dck_paths):
        dck_dir = os.path.dirname(dck_path)
        dck_name = os.path.basename(dck_path)

        # 检查是否已有成功结果
        if skip_existing and os.path.isdir(dck_dir):
            has_xls = any(
                f.endswith(".xls") and os.path.getsize(os.path.join(dck_dir, f)) > 100
                for f in os.listdir(dck_dir)
                if f.endswith(".xls")
            )
            if has_xls:
                results.append({"dck_path": dck_path, "status": "skipped", "log": "", "time": 0})
                skip_count += 1
                continue

        result = run_single_trnsys(dck_path, timeout)
        result["dck_path"] = dck_path

        if result["status"] == "success":
            success_count += 1
        else:
            fail_count += 1

        results.append(result)

        if (i + 1) % 10 == 0 or i == len(dck_paths) - 1:
            logger.info("  [%d/%d] %s %s (%.1fs)",
                        i + 1, len(dck_paths), dck_name,
                        result["status"].upper(), result["time"])

    logger.info("仿真统计: 成功=%d, 失败=%d, 跳过=%d", success_count, fail_count, skip_count)
    return results


if __name__ == "__main__":
    ensure_dirs()
    dck_files = []
    for root, dirs, files in os.walk(WORKSPACE_DIR):
        for f in sorted(files):
            if f.endswith(".dck"):
                dck_files.append(os.path.join(root, f))

    if dck_files:
        run_batch(dck_files)
    else:
        print("未找到 DCK 文件，请先运行采样和 DCK 修改")
