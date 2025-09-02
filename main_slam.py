import tkinter as tk
from tkinter import messagebox
import pandas as pd
import numpy as np
import math
import threading
import time
import serial
import struct


def polar_to_xy(angles_deg, distances):
    ang = np.deg2rad(angles_deg.astype(float))
    x = distances * np.cos(ang)
    y = distances * np.sin(ang)
    return np.stack([x, y], axis=1)

def best_fit_transform_2d(A, B):
    mu_A = A.mean(axis=0)
    mu_B = B.mean(axis=0)
    AA = A - mu_A
    BB = B - mu_B
    H = AA.T @ BB
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[1, :] *= -1
        R = Vt.T @ U.T
    t = mu_B - R @ mu_A
    T = np.eye(3)
    T[:2,:2] = R
    T[:2, 2] = t
    return R, t, T

def icp_2d(A, B, max_iters=30, tol=1e-5):
    R_total = np.eye(2)
    t_total = np.zeros(2)
    prev_error = np.inf

    A_current = A.copy()
    for _ in range(max_iters):
        dists = np.linalg.norm(A_current[:, None, :] - B[None, :, :], axis=2)
        idx = np.argmin(dists, axis=1)
        B_corr = B[idx]
        R_iter, t_iter, T_iter = best_fit_transform_2d(A_current, B_corr)

        R_total = R_iter @ R_total
        t_total = R_iter @ t_total + t_iter

        A_current = (A @ R_total.T) + t_total

        mean_error = np.mean(np.linalg.norm(A_current - B_corr, axis=1))
        if abs(prev_error - mean_error) < tol:
            break
        prev_error = mean_error

    T = np.eye(3)
    T[:2,:2] = R_total
    T[:2, 2] = t_total
    return T

def transform_points(T, pts):
    homo = np.hstack([pts, np.ones((pts.shape[0],1))])
    out = (T @ homo.T).T
    return out[:, :2]


PORT = 'COM4'        # Port for reading LD19 data
BAUDRATE = 230400    # Baudrate for LD19
PACKET_SIZE = 47     # LD19 packet size (bytes)
HEADER = b'\x54\x2c' # LD19 packet header

def parse_ld19_packet(packet):

    if packet[0] != 0x54 or packet[1] != 0x2c:
        return None
    sample_qty = packet[2] 
    start_angle = struct.unpack('<H', packet[3:5])[0] / 100.0
    end_angle   = struct.unpack('<H', packet[43:45])[0] / 100.0
    angle_diff = (end_angle - start_angle)
    if angle_diff < 0:
        angle_diff += 360
    angle_step = angle_diff / (sample_qty - 1) if sample_qty > 1 else 0
    points = []
    for i in range(sample_qty):
        idx = 5 + i*3
        if idx + 2 < len(packet):
            distance = struct.unpack('<H', packet[idx:idx+2])[0] / 1000.0
            confidence = packet[idx+2]
            angle = start_angle + angle_step * i
            if angle >= 360:
                angle -= 360
            if confidence > 0: 
                points.append((angle, distance, confidence))
    return points

def find_packet(ser):

    while True:
        byte = ser.read(1)
        if not byte:
            return None
        if byte == HEADER[:1]:
            next_byte = ser.read(1)
            if next_byte == HEADER[1:]:
                rest = ser.read(PACKET_SIZE - 2)
                if len(rest) == PACKET_SIZE - 2:
                    return byte + next_byte + rest

class LidarSLAMApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Live LiDAR SLAM Viewer")

        self.canvas = tk.Canvas(root, width=800, height=600, bg="white")
        self.canvas.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        controls = tk.Frame(root)
        controls.pack(side=tk.BOTTOM, fill=tk.X)

        self.start_live_btn = tk.Button(controls, text="Start Live", command=self.start_live)
        self.start_live_btn.pack(side=tk.LEFT, padx=5, pady=5)

        self.stop_live_btn = tk.Button(controls, text="Stop Live", command=self.stop_live)
        self.stop_live_btn.pack(side=tk.LEFT, padx=5)

        self.reset_btn = tk.Button(controls, text="Reset", command=self.reset)
        self.reset_btn.pack(side=tk.LEFT, padx=5)

        self.status = tk.Label(controls, text="Ready")
        self.status.pack(side=tk.RIGHT, padx=10)

        self.ser = None
        self.live_running = False
        self.scans = []
        self.points_world = []  
        self.scale = 8.0
        self.offset = (400, 300)
        self.traj_world = [(0.0, 0.0, 0.0)] 
        self.T_w = np.eye(3) 
        self.accumulated_points = [] 
        self.last_end_angle = 0.0

    def world_to_canvas(self, x, y):
        u = self.offset[0] + x * self.scale
        v = self.offset[1] - y * self.scale
        return (u, v)

    def draw_map(self):
        self.canvas.delete("all")
        u0, v0 = self.world_to_canvas(0, 0)
        self.canvas.create_line(u0 - 50, v0, u0 + 50, v0, fill="gray")
        self.canvas.create_line(u0, v0 - 50, u0, v0 + 50, fill="gray")

        for (x, y) in self.points_world[-20000:]:
            u, v = self.world_to_canvas(x, y)
            self.canvas.create_rectangle(u, v, u + 1, v + 1, outline="#000000")

        if self.traj_world:
            x, y, th = self.traj_world[-1]
            u, v = self.world_to_canvas(x, y)
            self.canvas.create_oval(u - 4, v - 4, u + 4, v + 4, outline="#ff0000")
            u2, v2 = self.world_to_canvas(x + 0.8 * math.cos(th), y + 0.8 * math.sin(th))
            self.canvas.create_line(u, v, u2, v2, fill="#ff0000", width=2)

    def reset(self):
        self.points_world = []
        self.traj_world = [(0.0, 0.0, 0.0)]
        self.T_w = np.eye(3)
        self.scans = []
        self.accumulated_points = []
        self.last_end_angle = 0.0
        self.draw_map()

    def start_live(self):
        if self.live_running:
            return
        try:
            self.ser = serial.Serial(PORT, BAUDRATE, timeout=1)
            self.live_running = True
            self.reset()
            threading.Thread(target=self.run_live, daemon=True).start()
            self.status.config(text="Live mode running")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to open serial port: {e}")

    def stop_live(self):
        self.live_running = False
        if self.ser:
            self.ser.close()
            self.ser = None
        self.status.config(text="Live mode stopped")

    def process_scan(self, points):
        df = pd.DataFrame(points, columns=["angle", "distance", "confidence"])
        df = df.sort_values("angle")
        A = df["angle"].to_numpy()
        D = df["distance"].to_numpy()
        scan_xy = polar_to_xy(A, D)
        self.scans.append(scan_xy)

        if len(self.scans) == 1:
            pts_w = transform_points(self.T_w, scan_xy)
            self.points_world.extend(pts_w.tolist())
        else:
            prev_scan = self.scans[-2]
            T_prev_to_curr = icp_2d(scan_xy, prev_scan)
            R = T_prev_to_curr[:2, :2]
            t = T_prev_to_curr[:2, 2]
            T_inv = np.eye(3)
            T_inv[:2, :2] = R.T
            T_inv[:2, 2] = -R.T @ t
            self.T_w = self.T_w @ T_inv

   
            x, y = self.T_w[0, 2], self.T_w[1, 2]
            th = math.atan2(self.T_w[1, 0], self.T_w[0, 0])
            self.traj_world.append((x, y, th))

 
            pts_w = transform_points(self.T_w, scan_xy)
            self.points_world.extend(pts_w.tolist())

  
        self.root.after(0, self.draw_map)

    def run_live(self):
        while self.live_running:
            packet = find_packet(self.ser)
            if packet:
                points = parse_ld19_packet(packet)
                if points:
                    start_angle = points[0][0]
                    end_angle = points[-1][0]

    
                    if start_angle < self.last_end_angle - 10.0:
                        if self.accumulated_points:
                            self.process_scan(self.accumulated_points)
                        self.accumulated_points = []

                    self.accumulated_points.extend(points)
                    self.last_end_angle = end_angle

def main():
    root = tk.Tk()
    app = LidarSLAMApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()