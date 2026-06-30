import cv2
import numpy as np
import serial
import time
import threading
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk


CAM_INDEX = 2
SERIAL_PORT = "COM6"
BAUDRATE = 115200
MAX_DISPLAY_W = 900
MAX_DISPLAY_H = 600
MIN_CONTOUR_AREA = 500
HANDSHAKE_TIMEOUT = 5


PIXELS_PER_CM = 35


class FiguraBase:
    shape_val = None
    shape_name = None

    def score(self, cnt, approx):
        """Return (ok:bool, score:float). score mayor = mejor match"""
        return False, 0.0


class Circulo(FiguraBase):
    shape_val = 0
    shape_name = "Circulo"

    def score(self, cnt, approx):
        area = cv2.contourArea(cnt)
        if area <= 0:
            return False, 0.0
        per = cv2.arcLength(cnt, True)
        if per <= 0:
            return False, 0.0

        circularidad = 4.0 * np.pi * area / (per * per)  
        x, y, w, h = cv2.boundingRect(cnt)
        if w == 0 or h == 0:
            return False, 0.0
        ratio = min(w, h) / max(w, h)  

        ok = (circularidad > 0.78) and (ratio > 0.75)
        sc = 0.75 * circularidad + 0.25 * ratio
        return ok, sc


class Rectangulo(FiguraBase):
    shape_val = 1
    shape_name = "Rectangulo"

    def score(self, cnt, approx):
        per = cv2.arcLength(cnt, True)
        if per <= 0:
            return False, 0.0

        
        approx2 = cv2.approxPolyDP(cnt, 0.035 * per, True)
        if len(approx2) != 4:
            return False, 0.0

        if not cv2.isContourConvex(approx2):
            return False, 0.0

        pts = approx2.reshape(4, 2).astype(np.float32)

        
        ang_err = []
        for i in range(4):
            p1 = pts[i]
            p2 = pts[(i + 1) % 4]
            p3 = pts[(i + 2) % 4]
            v1 = p1 - p2
            v2 = p3 - p2
            mag = (np.linalg.norm(v1) * np.linalg.norm(v2))
            if mag == 0:
                return False, 0.0
            cosang = np.clip(np.dot(v1, v2) / mag, -1.0, 1.0)
            angle = np.degrees(np.arccos(cosang))
            # tolerancia más amplia
            if angle < 60 or angle > 120:
                return False, 0.0
            ang_err.append(abs(angle - 90.0))

        # score: mientras más cerca a 90°, mejor
        mean_err = float(np.mean(ang_err)) if ang_err else 999.0
        sc = max(0.0, 1.0 - (mean_err / 35.0))
        return True, sc


FIGURAS = [Circulo(), Rectangulo()]


def clasificar_figura(cnt):
    per = cv2.arcLength(cnt, True)
    if per <= 0:
        return None, None
    approx = cv2.approxPolyDP(cnt, 0.02 * per, True)

    best = None
    best_sc = -1.0
    for f in FIGURAS:
        ok, sc = f.score(cnt, approx)
        if ok and sc > best_sc:
            best = f
            best_sc = sc
    return best, approx


def order_points_esi_esd_eid_eii(pts):
    """
    pts llega como [(ESI),(ESD),(EID),(EII)]
    """
    return np.array(pts, dtype=np.float32)


def warp_board(frame_bgr, src_pts, real_w_cm, real_h_cm, ppcm=PIXELS_PER_CM):
    """
    Aplana el tablero a una vista recta con tamaño fijo en pixeles.
    """
    W = max(1, int(real_w_cm * ppcm))
    H = max(1, int(real_h_cm * ppcm))

    dst_pts = np.array([
        [0, 0],         
        [W - 1, 0],     
        [W - 1, H - 1], 
        [0, H - 1],     
    ], dtype=np.float32)

    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warp = cv2.warpPerspective(frame_bgr, M, (W, H))
    return warp


class SingleWindowApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Separacion por formas en un tablero")
        self.root.geometry("1240x760")

        self.cap = None
        self.running = False
        self.frame_bgr = None
        self.display_imgtk = None
        self.scale = 1.0

        self.calib_points = []   
        self.calib_points_frame = []  

        self.processing = False
        self.results_cm = []

        self.build_ui()
        self.start_camera()

    def build_ui(self):
        top = tk.Frame(self.root)
        top.pack(side="top", fill="x", padx=8, pady=6)

        tk.Label(top, text="Ancho en cm [Eje X]:").pack(side="left")
        self.entry_w = tk.Entry(top, width=8)
        self.entry_w.pack(side="left", padx=6)
        self.entry_w.insert(0, "23.4")
        tk.Label(top, text="Alto en cm [Eje Y]:").pack(side="left")
        self.entry_h = tk.Entry(top, width=8)
        self.entry_h.pack(side="left", padx=6)
        self.entry_h.insert(0, "24.6")

        self.btn_restart = tk.Button(top, text="Reiniciar", command=self.on_restart, bg="#FF8C00", fg="white")
        self.btn_restart.pack(side="left", padx=12)

        info_lbl = tk.Label(top, text="Calibra en orden ESI1, ESD2, EID3, EII4", fg="blue")
        info_lbl.pack(side="left", padx=8)

        self.canvas_frame = tk.Frame(self.root, bd=2, relief="sunken")
        self.canvas_frame.place(x=10, y=60, width=900, height=660)

        self.canvas = tk.Canvas(self.canvas_frame, width=900, height=660, bg="black")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<ButtonPress-1>", self.on_mouse_down)

        right_frame = tk.Frame(self.root)
        right_frame.place(x=920, y=60, width=300, height=660)

        tk.Label(right_frame, text="Resultados", font=("Arial", 12, "bold")).pack(anchor="nw", pady=(4, 2))

        columns = ("tipo", "x_cm", "y_cm")
        self.tree = ttk.Treeview(right_frame, columns=columns, show="headings", height=12)
        self.tree.heading("tipo", text="Forma")
        self.tree.heading("x_cm", text="X (cm)")
        self.tree.heading("y_cm", text="Y (cm)")
        self.tree.column("tipo", width=110, anchor="center")
        self.tree.column("x_cm", width=80, anchor="center")
        self.tree.column("y_cm", width=80, anchor="center")
        self.tree.pack(fill="x", padx=4, pady=(0, 8))

        tk.Label(right_frame, text="Mensajes", font=("Arial", 12, "bold")).pack(anchor="nw")
        self.txt_log = tk.Text(right_frame, height=20)
        self.txt_log.pack(fill="both", padx=4, pady=(0, 4), expand=True)

        self.log("Iniciando Camara")

    def log(self, msg):
        self.txt_log.insert(tk.END, msg + "\n")
        self.txt_log.see(tk.END)

    def clear_results(self):
        for it in self.tree.get_children():
            self.tree.delete(it)
        self.results_cm = []

    def start_camera(self):
        try:
            self.cap = cv2.VideoCapture(CAM_INDEX)
            if not self.cap.isOpened():
                raise Exception(f"No fue encontrada la camara {CAM_INDEX}")
            self.running = True
            self.update_frame()
            self.log("Camara Encontrada.")
        except Exception as e:
            self.log(f"Error: {e}")
            messagebox.showerror("Error en la camara", str(e))

    def stop_camera(self):
        self.running = False
        if self.cap:
            try:
                self.cap.release()
            except:
                pass
            self.cap = None
        self.log("Camara apagada.")

    def update_frame(self):
        if not self.running or self.processing:
            return
        ret, frame = self.cap.read()
        if not ret:
            self.root.after(10, self.update_frame)
            return

        self.frame_bgr = frame.copy()
        self.prepare_display(frame)

        self.canvas.delete("calipoint")
        for idx, (xd, yd) in enumerate(self.calib_points, start=1):
            r = 6
            self.canvas.create_oval(xd - r, yd - r, xd + r, yd + r, outline="lime", width=2, tags="calipoint")
            self.canvas.create_text(xd + 12, yd, text=str(idx), anchor="w",
                                    font=("Arial", 12, "bold"), fill="yellow", tags="calipoint")

        self.root.after(15, self.update_frame)

    def prepare_display(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        scale_w = min(MAX_DISPLAY_W / w, 1.0)
        scale_h = min(MAX_DISPLAY_H / h, 1.0)
        self.scale = min(scale_w, scale_h)
        disp_w = int(w * self.scale)
        disp_h = int(h * self.scale)

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(frame_rgb).resize((disp_w, disp_h), Image.BILINEAR)
        self.display_imgtk = ImageTk.PhotoImage(pil)

        self.canvas.config(width=disp_w, height=disp_h)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.display_imgtk)
        self.canvas.image = self.display_imgtk

    def canvas_to_frame(self, x_disp, y_disp):
        x = int(x_disp / self.scale)
        y = int(y_disp / self.scale)
        h, w = self.frame_bgr.shape[:2]
        x = max(0, min(w - 1, x))
        y = max(0, min(h - 1, y))
        return x, y

    def on_mouse_down(self, event):
        if self.frame_bgr is None or self.processing:
            return

        if len(self.calib_points) >= 4:
            self.log("Puntos ya registrados.")
            return

        self.calib_points.append((event.x, event.y))
        xf, yf = self.canvas_to_frame(event.x, event.y)
        self.calib_points_frame.append((xf, yf))

        self.log(f"Punto {len(self.calib_points)} registrado =({event.x},{event.y}) frame=({xf},{yf})")

        if len(self.calib_points) == 4:
            self.processing = True
            self.stop_camera()
            threading.Thread(target=self.process_warp_and_send, daemon=True).start()

    def process_warp_and_send(self):
        try:
            try:
                real_w = float(self.entry_w.get())
                real_h = float(self.entry_h.get())
            except:
                self.log("Error: Ingresa el ancho y alto reales (cm) válidos.")
                self.processing = False
                return

            
            src_pts = order_points_esi_esd_eid_eii(self.calib_points_frame)
            warp = warp_board(self.frame_bgr, src_pts, real_w, real_h, ppcm=PIXELS_PER_CM)

            
            hsv = cv2.cvtColor(warp, cv2.COLOR_BGR2HSV)
            lower_blue = np.array([90, 80, 40])
            upper_blue = np.array([130, 255, 255])
            mask = cv2.inRange(hsv, lower_blue, upper_blue)

            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
            mask = cv2.GaussianBlur(mask, (5, 5), 0)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            self.results_cm = []
            output = warp.copy()
            found_any = False

            W = output.shape[1]
            H = output.shape[0]
            centro_x_pixeles = W // 2

            
            cm_per_px = 1.0 / float(PIXELS_PER_CM)

            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < MIN_CONTOUR_AREA:
                    continue

                M = cv2.moments(cnt)
                if M["m00"] == 0:
                    continue
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])

                figura, approx = clasificar_figura(cnt)
                if figura is None:
                    continue

               
                x_cm = round(cy * cm_per_px, 2)
                y_cm = round(((cx - centro_x_pixeles) * cm_per_px), 2)

                

                self.results_cm.append((figura.shape_val, x_cm, y_cm))
                found_any = True

                cv2.drawContours(output, [approx], -1, (0, 255, 0), 2)
                cv2.circle(output, (cx, cy), 5, (0, 0, 255), -1)
                cv2.putText(output, figura.shape_name, (cx + 8, cy - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

            
            font = cv2.FONT_HERSHEY_SIMPLEX
            y_axis_pos = 10
            line_color = (255, 255, 255)
            text_color = (255, 0, 255)

            cv2.line(output, (0, y_axis_pos), (W, y_axis_pos), line_color, 1)
            cv2.line(output, (centro_x_pixeles, y_axis_pos - 5), (centro_x_pixeles, y_axis_pos + 5), line_color, 2)

            cv2.line(output, (centro_x_pixeles, 0), (centro_x_pixeles, H), line_color, 1)
            cv2.line(output, (centro_x_pixeles - 5, 0), (centro_x_pixeles + 5, 0), line_color, 2)

            cv2.putText(output, "Y+", (W - 30, y_axis_pos - 10), font, 0.4, text_color, 1)
            cv2.putText(output, "Y-", (10, y_axis_pos - 10), font, 0.4, text_color, 1)
            cv2.putText(output, "X+", (centro_x_pixeles + 10, H - 10), font, 0.4, text_color, 1)
            cv2.putText(output, "(0,0)", (centro_x_pixeles + 10, y_axis_pos + 20), font, 0.4, line_color, 1)

            self.display_roi_on_canvas(output)

            
            for it in self.tree.get_children():
                self.tree.delete(it)

            if not found_any:
                self.log("No se detectó ningun objeto con las condiciones adecuadas.")
            else:
                for item in self.results_cm:
                    s = "Rectangulo" if item[0] == 1 else "Circulo"
                    self.tree.insert("", "end", values=(s, f"{item[1]:.2f}", f"{item[2]:.2f}"))
                    self.log(f"{s} → X={item[1]:.2f} cm | Y={item[2]:.2f} cm")

            
            if not found_any:
                self.log("No hay datos de envio")
            else:
                try:
                    ser = serial.Serial(SERIAL_PORT, BAUDRATE, timeout=HANDSHAKE_TIMEOUT)
                    time.sleep(2)
                except Exception as e:
                    self.log(f"No se pudo abrir {SERIAL_PORT}: {e}")
                    self.processing = False
                    return

                try:
                    self.log("Iniciando Comunicacion (Handshake)")
                    ser.write(b'S')
                    start_t = time.time()
                    ready_signal = ''
                    while ready_signal != 'R' and (time.time() - start_t) < HANDSHAKE_TIMEOUT:
                        if ser.in_waiting > 0:
                            ready_signal = ser.read().decode(errors="ignore").strip()
                            if ready_signal == 'R':
                                break
                        time.sleep(0.01)

                    if ready_signal == 'R':
                        self.log("Handshake exitoso. Envio de datos")
                        data_string = ";".join([f"[{int(r[0])},{r[1]:.2f},{r[2]:.2f}]" for r in self.results_cm])
                        self.log(f"📡 Enviando: {data_string}")
                        ser.write((data_string + "\n").encode())
                        time.sleep(0.2)
                        self.log("Datos enviados correctamente.")
                    else:
                        self.log(f"Fallo el Handshake: '{ready_signal}'")
                        self.log("Asegurarse de que todo este configurado correctamente")
                except Exception as e:
                    self.log(f"No se pudo enviar por el puerto serial: {e}")
                finally:
                    try:
                        if ser and ser.is_open:
                            ser.close()
                    except:
                        pass

        finally:
            self.processing = False

    def display_roi_on_canvas(self, roi_bgr):
        roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
        h, w = roi_rgb.shape[:2]

        
        scale_w = min(MAX_DISPLAY_W / w, 1.0)
        scale_h = min(MAX_DISPLAY_H / h, 1.0)
        disp_scale = min(scale_w, scale_h)
        disp_w = int(w * disp_scale)
        disp_h = int(h * disp_scale)

        pil = Image.fromarray(roi_rgb).resize((disp_w, disp_h), Image.BILINEAR)
        imgtk = ImageTk.PhotoImage(pil)
        self.canvas.delete("all")
        self.canvas.config(width=disp_w, height=disp_h)
        self.canvas.create_image(0, 0, anchor="nw", image=imgtk)
        self.canvas.image = imgtk

    def on_restart(self):
        self.canvas.delete("all")
        self.clear_results()
        self.calib_points = []
        self.calib_points_frame = []
        self.processing = False
        self.start_camera()
        self.log("Reiniciando")

    def close(self):
        self.running = False
        if self.cap:
            try:
                self.cap.release()
            except:
                pass
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = SingleWindowApp(root)

    def on_closing():
        app.close()

    root.protocol("WM_DELETE_WINDOW", on_closing)
    root.mainloop()