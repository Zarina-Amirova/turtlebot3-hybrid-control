#!/usr/bin/env python3
"""
trajectory_painter.py  --  Draw trajectory on a 5x5m grid, publish to ROS 2.

The canvas represents exactly 5x5 metres (matching Gazebo world box5x5.sdf).
Grid lines every 1 metre. Origin (0,0) at canvas centre.

Usage:
    python3 trajectory_painter.py
    python3 trajectory_painter.py --topic /waypoints --frame map --scale 0.01

Controls:
    LMB drag  - draw path
    RMB       - undo last stroke
    Ctrl+Z    - undo
    Ctrl+S    - save CSV
    Ctrl+O    - load CSV
    Enter     - send to ROS 2  (publishes nav_msgs/Path to --topic)
    R         - clear canvas
    G         - toggle grid labels
"""

import argparse
import csv
import math
import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox

try:
    import rclpy
    from nav_msgs.msg import Path
    from geometry_msgs.msg import PoseStamped, Twist
    HAS_ROS = True
except ImportError:
    HAS_ROS = False

# ─── World / canvas geometry ──────────────────────────────────────────────────
WORLD_M   = 5.0          # world is 5 x 5 metres
CANVAS_PX = 700          # canvas size in pixels (square)
M_PER_PX  = WORLD_M / CANVAS_PX   # ~0.00714 m/px
GRID_M    = 1.0          # grid lines every 1 metre

# ─── Colours ──────────────────────────────────────────────────────────────────
BG          = "#1a1a2e"
WALL_COLOR  = "#3a3a5c"
GRID_COLOR  = "#252540"
GRID_LABEL  = "#4a4a70"
AXIS_COLOR  = "#383870"
PATH_COLOR  = "#4fc3f7"
WP_S_COLOR  = "#a5d6a7"
WP_E_COLOR  = "#ff8a65"
ROBOT_COLOR = "#a5d6a7"
ROBOT_BORDER= "#ffffff"


class RosWorker(threading.Thread):
    def __init__(self, frame, topic, cmd):
        super().__init__(daemon=True)
        self.frame = frame
        self.topic = topic
        self.cmd   = cmd
        self.node  = None
        self._ready = threading.Event()
        self._pp = None
        self._cp = None

    def run(self):
        rclpy.init()
        self.node = rclpy.create_node("traj_painter")
        self._pp = self.node.create_publisher(Path,  self.topic, 10)
        self._cp = self.node.create_publisher(Twist, self.cmd,   10)
        self._ready.set()
        rclpy.spin(self.node)

    def wait_ready(self, t=5):
        return self._ready.wait(t)

    def pub_path(self, pts_m):
        msg = Path()
        msg.header.frame_id = self.frame
        msg.header.stamp = self.node.get_clock().now().to_msg()
        for x, y in pts_m:
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x = float(x)
            ps.pose.position.y = float(y)
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)
        self._pp.publish(msg)

    def pub_stop(self):
        if self._cp:
            self._cp.publish(Twist())

    def destroy(self):
        if self.node:
            self.node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


class App:
    def __init__(self, root, args):
        self.root    = root
        self.args    = args
        self.strokes = []
        self.redo    = []
        self._robot  = None
        self._labels = True
        self._drawing= False
        self._sim    = None
        self.ros     = None
        self.ros_ok  = False

        root.title("Trajectory Painter  ->  Gazebo 5x5 m")
        root.configure(bg="#13131f")
        root.resizable(False, False)

        self._build_ui()
        self._bind()
        self._redraw()

        if HAS_ROS:
            self._ros_init()
        else:
            self._status("[NO ROS] ROS 2 not found -- CSV/preview mode")

    # ── UI ────────────────────────────────────────────────────────────────────
    def _build_ui(self):
        top = tk.Frame(self.root, bg="#13131f", pady=6)
        top.pack(fill=tk.X, padx=8)

        base = dict(
            relief=tk.FLAT, padx=12, pady=5,
            font=("Helvetica", 10),
            activebackground="#45475a",
            activeforeground="white",
            cursor="hand2",
        )

        def btn(text, cmd, fg="#cdd6f4", bg="#2a2a3e"):
            b = tk.Button(top, text=text, command=cmd,
                          bg=bg, fg=fg, **base)
            b.pack(side=tk.LEFT, padx=3)
            return b

        btn("Send",     self.send,       fg="#4fc3f7", bg="#1e4d6b")
        btn("Stop",     self.stop)
        btn("Clear",    self.clear)
        btn("Undo",     self.undo)
        btn("Save CSV", self.save)
        btn("Load CSV", self.load)
        btn("Labels",   self.toggle_labels)

        # canvas — square, exactly CANVAS_PX
        self.canvas = tk.Canvas(
            self.root,
            width=CANVAS_PX, height=CANVAS_PX,
            bg=BG, highlightthickness=2,
            highlightbackground=WALL_COLOR,
            cursor="crosshair",
        )
        self.canvas.pack(padx=8, pady=(0, 4))

        self.stv = tk.StringVar(
            value="Ready. Draw with LMB (left button). Enter = send to ROS."
        )
        tk.Label(
            self.root, textvariable=self.stv,
            bg="#13131f", fg="#888",
            font=("Helvetica", 9), anchor=tk.W,
        ).pack(fill=tk.X, padx=10, pady=(0, 6))

    # ── events ────────────────────────────────────────────────────────────────
    def _bind(self):
        c = self.canvas
        c.bind("<ButtonPress-1>",   self._dn)
        c.bind("<B1-Motion>",       self._mv)
        c.bind("<ButtonRelease-1>", self._up)
        c.bind("<ButtonPress-3>",   lambda e: self.undo())
        self.root.bind("<Return>",    lambda e: self.send())
        self.root.bind("<r>",         lambda e: self.clear())
        self.root.bind("<g>",         lambda e: self.toggle_labels())
        self.root.bind("<Control-z>", lambda e: self.undo())
        self.root.bind("<Control-s>", lambda e: self.save())
        self.root.bind("<Control-o>", lambda e: self.load())
        self.root.protocol("WM_DELETE_WINDOW", self._close)

    def _dn(self, e):
        if not self._in_bounds(e.x, e.y):
            return
        self.redo.clear()
        self.strokes.append([(e.x, e.y)])
        self._drawing = True
        self._redraw()

    def _mv(self, e):
        if not self._drawing or not self.strokes:
            return
        x = max(0, min(e.x, CANVAS_PX))
        y = max(0, min(e.y, CANVAS_PX))
        lx, ly = self.strokes[-1][-1]
        if math.hypot(x - lx, y - ly) < 3:
            return
        self.strokes[-1].append((x, y))
        self._redraw()

    def _up(self, e):
        self._drawing = False
        n = sum(len(s) for s in self.strokes)
        d = self._dist()
        self._status(
            f"Points: {n}  |  Path length: {d:.2f} m  |  Enter = send"
        )

    def _in_bounds(self, x, y):
        return 0 <= x <= CANVAS_PX and 0 <= y <= CANVAS_PX

    # ── draw ──────────────────────────────────────────────────────────────────
    def _px_to_m(self, px, py):
        """Canvas pixels -> Gazebo metres.  Origin at canvas centre."""
        cx = cy = CANVAS_PX / 2
        return (px - cx) * M_PER_PX, (cy - py) * M_PER_PX

    def _m_to_px(self, xm, ym):
        cx = cy = CANVAS_PX / 2
        return cx + xm / M_PER_PX, cy - ym / M_PER_PX

    def _redraw(self):
        c = self.canvas
        c.delete("all")
        CP = CANVAS_PX

        # ── background fill ──
        c.create_rectangle(0, 0, CP, CP, fill=BG, outline="")

        # ── grid (1 m spacing) ──
        steps = int(WORLD_M / GRID_M)
        for i in range(-steps, steps + 1):
            px, _ = self._m_to_px(i * GRID_M, 0)
            _, py = self._m_to_px(0, i * GRID_M)
            is_axis = (i == 0)
            col = AXIS_COLOR if is_axis else GRID_COLOR
            w   = 1 if is_axis else 1
            c.create_line(px, 0, px, CP, fill=col, width=w)
            c.create_line(0, py, CP, py, fill=col, width=w)

        # ── grid labels ──
        if self._labels:
            for i in range(-steps, steps + 1):
                if i == 0:
                    continue
                xm = i * GRID_M
                px, _ = self._m_to_px(xm, 0)
                _, py = self._m_to_px(0, xm)
                cx = CANVAS_PX / 2
                c.create_text(px, cx + 10,
                              text=f"{xm:.0f}", fill=GRID_LABEL,
                              font=("Helvetica", 7))
                c.create_text(cx - 14, py,
                              text=f"{xm:.0f}", fill=GRID_LABEL,
                              font=("Helvetica", 7))
            # origin label
            ox, oy = self._m_to_px(0, 0)
            c.create_text(ox + 8, oy - 8,
                          text="0", fill=GRID_LABEL,
                          font=("Helvetica", 7))

        # ── arena border (5x5 m walls) ──
        bx0, _ = self._m_to_px(-2.5, 0)
        bx1, _ = self._m_to_px( 2.5, 0)
        _, by0  = self._m_to_px(0,  2.5)
        _, by1  = self._m_to_px(0, -2.5)
        c.create_rectangle(bx0, by0, bx1, by1,
                           outline=WALL_COLOR, width=2, fill="")

        # ── drawn strokes ──
        for s in self.strokes:
            if len(s) < 2:
                if s:
                    x, y = s[0]
                    c.create_oval(x-3, y-3, x+3, y+3,
                                  fill=PATH_COLOR, outline="")
                continue
            flat = [v for p in s for v in p]
            c.create_line(flat, fill=PATH_COLOR, width=2,
                          smooth=True, splinesteps=14,
                          capstyle=tk.ROUND, joinstyle=tk.ROUND)
            x0, y0 = s[0]
            xn, yn = s[-1]
            for xp, yp, lbl, col in [
                (x0, y0, "S", WP_S_COLOR),
                (xn, yn, "E", WP_E_COLOR),
            ]:
                r = 5
                c.create_oval(xp-r, yp-r, xp+r, yp+r,
                              fill=col, outline="")
                c.create_text(xp, yp - 14,
                              text=lbl, fill=col,
                              font=("Helvetica", 8, "bold"))

        # ── robot marker ──
        if self._robot:
            rx, ry = self._robot
            r = 7
            c.create_oval(rx-r, ry-r, rx+r, ry+r,
                          fill=ROBOT_COLOR, outline=ROBOT_BORDER, width=1)
            c.create_line(rx, ry, rx, ry - 12,
                          fill=ROBOT_BORDER, width=1)

        # ── info overlay ──
        n = sum(len(s) for s in self.strokes)
        c.create_text(6, 6, anchor=tk.NW,
                      text=f"Points: {n}  |  {self._dist():.2f} m",
                      fill="#555", font=("Helvetica", 8))
        if not HAS_ROS:
            c.create_text(CP - 6, 6, anchor=tk.NE,
                          text="ROS 2 not found",
                          fill="#f38ba8", font=("Helvetica", 8))

    # ── helpers ───────────────────────────────────────────────────────────────
    def _dist(self):
        d = 0.0
        for s in self.strokes:
            for i in range(1, len(s)):
                dx = (s[i][0] - s[i-1][0]) * M_PER_PX
                dy = (s[i][1] - s[i-1][1]) * M_PER_PX
                d += math.hypot(dx, dy)
        return d

    def _all_px(self):
        return [p for s in self.strokes for p in s]

    def _all_m(self):
        return [self._px_to_m(px, py) for px, py in self._all_px()]

    # ── ROS ───────────────────────────────────────────────────────────────────
    def _ros_init(self):
        try:
            self.ros = RosWorker(
                self.args.frame,
                self.args.topic,
                self.args.cmd_topic,
            )
            self.ros.start()
            if self.ros.wait_ready():
                self.ros_ok = True
                self._status(
                    f"[OK] ROS 2 ready  "
                    f"topic:{self.args.topic}  frame:{self.args.frame}"
                )
            else:
                self._status("[WARN] ROS 2 timeout -- check your setup.bash")
        except Exception as ex:
            self._status(f"[ERR] ROS init failed: {ex}")

    def send(self):
        pts_m = self._all_m()
        if not pts_m:
            self._status("[WARN] Draw a path first!")
            return
        if HAS_ROS and self.ros_ok:
            self.ros.pub_path(pts_m)
            self._status(
                f"[SENT] {len(pts_m)} waypoints -> {self.args.topic}"
            )
        else:
            lines = "\n".join(
                f"  {i:4d}: x={x:+.3f}  y={y:+.3f}"
                for i, (x, y) in enumerate(pts_m[:14])
            )
            if len(pts_m) > 14:
                lines += f"\n  ... and {len(pts_m) - 14} more"
            messagebox.showinfo(
                "Waypoints (metres)",
                f"Total: {len(pts_m)} points\n\n{lines}",
            )
        self._anim_robot(self._all_px())

    def stop(self):
        if self._sim:
            self.root.after_cancel(self._sim)
            self._sim = None
        self._robot = None
        if HAS_ROS and self.ros_ok:
            self.ros.pub_stop()
            self._status("[STOP] Stop command sent to /cmd_vel")
        self._redraw()

    def _anim_robot(self, pts, i=0):
        if i >= len(pts):
            self._robot = None
            self._redraw()
            self._status("[DONE] Animation finished")
            return
        self._robot = pts[i]
        self._redraw()
        delay = max(6, 3000 // max(len(pts), 1))
        self._sim = self.root.after(delay, self._anim_robot, pts, i + 2)

    # ── actions ───────────────────────────────────────────────────────────────
    def clear(self):
        self.redo += self.strokes
        self.strokes.clear()
        self._robot = None
        if self._sim:
            self.root.after_cancel(self._sim)
            self._sim = None
        self._redraw()
        self._status("Canvas cleared")

    def undo(self):
        if self.strokes:
            self.redo.append(self.strokes.pop())
            self._redraw()

    def toggle_labels(self):
        self._labels = not self._labels
        self._redraw()

    def save(self):
        pts_m = self._all_m()
        if not pts_m:
            self._status("[WARN] Nothing to save")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv")],
            title="Save trajectory",
        )
        if not path:
            return
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["x_m", "y_m"])
            w.writerows(pts_m)
        self._status(
            f"[SAVED] {os.path.basename(path)}  ({len(pts_m)} points)"
        )

    def load(self):
        path = filedialog.askopenfilename(
            filetypes=[("CSV", "*.csv")],
            title="Load trajectory",
        )
        if not path:
            return
        pts = []
        with open(path) as f:
            for row in csv.DictReader(f):
                px, py = self._m_to_px(float(row["x_m"]), float(row["y_m"]))
                pts.append((px, py))
        if pts:
            self.strokes.append(pts)
            self._redraw()
        self._status(
            f"[LOADED] {os.path.basename(path)}  ({len(pts)} points)"
        )

    def _status(self, text):
        self.stv.set(text)

    def _close(self):
        if self.ros:
            self.ros.destroy()
        self.root.destroy()


# ─── main ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Draw trajectory on 5x5m grid, publish to ROS 2"
    )
    parser.add_argument("--frame",     default="map",
                        help="ROS frame_id (default: map)")
    parser.add_argument("--topic",     default="/waypoints",
                        help="nav_msgs/Path topic (default: /waypoints)")
    parser.add_argument("--cmd-topic", default="/cmd_vel",
                        help="Twist stop topic (default: /cmd_vel)")
    args = parser.parse_args()

    root = tk.Tk()
    root.geometry(f"{CANVAS_PX + 16}x{CANVAS_PX + 90}")
    App(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()