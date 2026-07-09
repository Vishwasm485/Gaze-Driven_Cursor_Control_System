import os
import sys
import subprocess
import customtkinter as ctk
from PIL import Image
import numpy as np

# ---------------- CONFIG ----------------
BG_IMAGE_PATH = r"D:\Eye_Gaze_Control\launcher\assets\bgeye1.jpg"
CALIB_FILE = r"D:\Eye_Gaze_Control\models\calibration_cnn_lstm_ui.npz"
CALIB_SCRIPT = r"D:\Eye_Gaze_Control\app\calibration1.py"
REALTIME_SCRIPT = r"D:\Eye_Gaze_Control\app\ui_embedded.py"
# ---------------------------------------


class GazeLauncher(ctk.CTk):

    def __init__(self):
        super().__init__()

        self.title("Gaze-Driven Cursor Control")
        self.state("zoomed")
        self.minsize(1100, 650)

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        # ---------- ROOT ----------
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=1)

        # ---------- BACKGROUND IMAGE ----------
        if not os.path.exists(BG_IMAGE_PATH):
            raise FileNotFoundError(f"Background image not found: {BG_IMAGE_PATH}")

        bg_img = Image.open(BG_IMAGE_PATH)

        self.bg_image = ctk.CTkImage(
            light_image=bg_img,
            dark_image=bg_img,
            size=(1920, 1080)
        )

        self.bg_label = ctk.CTkLabel(
            self,
            image=self.bg_image,
            text=""
        )
        self.bg_label.grid(row=0, column=0, sticky="nsew")

        # ---------- SIDEBAR (ON IMAGE) ----------
        self.sidebar = ctk.CTkFrame(
            self.bg_label,
            width=230,
            corner_radius=0,
            fg_color=("#e6e9ef", "#141414")
        )
        self.sidebar.place(relx=0, rely=0, relheight=1)

        ctk.CTkLabel(
            self.sidebar,
            text="GAZE\nCONTROL",
            font=("Segoe UI", 22, "bold"),
            justify="center"
        ).pack(pady=(40, 50))

        self.add_menu("Home", self.show_home)
        self.add_menu("Results", self.show_results)
        self.add_menu("Settings", self.show_settings)
        self.add_menu("About / Help", self.show_about)

        ctk.CTkButton(
            self.sidebar,
            text="Exit",
            fg_color="#8b0000",
            hover_color="#a00000",
            command=self.destroy
        ).pack(side="bottom", pady=30, padx=20, fill="x")

        # ---------- MAIN CARD ----------
        self.card = ctk.CTkFrame(
            self.bg_label,
            width=820,
            height=600,
            corner_radius=30,
            fg_color=("#ffffff", "#1e1e1e")
        )
        self.card.place(relx=0.6, rely=0.5, anchor="center")

        self.card_inner = ctk.CTkFrame(self.card, fg_color="transparent")
        self.card_inner.pack(fill="both", expand=True, padx=60, pady=45)

        self.show_home()

    # ---------- MENU ----------
    def add_menu(self, text, command):
        ctk.CTkButton(
            self.sidebar,
            text=text,
            height=46,
            anchor="w",
            font=("Segoe UI", 15),
            command=command
        ).pack(padx=20, pady=8, fill="x")

    def clear_card(self):
        for w in self.card_inner.winfo_children():
            w.destroy()

    # ---------- PAGES ----------
    def show_home(self):
        self.clear_card()

        ctk.CTkLabel(
            self.card_inner,
            text="Gaze-Driven Cursor Control",
            font=("Segoe UI", 34, "bold")
        ).pack(pady=(0, 30))

        ctk.CTkLabel(
            self.card_inner,
            text=(
                "• Sit comfortably facing the camera\n"
                "• Ensure good lighting\n"
                "• Keep your head steady\n"
                "• Follow calibration points carefully"
            ),
            font=("Segoe UI", 16),
            justify="left"
        ).pack(anchor="w", pady=(0, 40))

        ctk.CTkButton(
            self.card_inner,
            text="▶ Run Calibration",
            height=52,
            font=("Segoe UI", 16),
            command=self.run_calibration
        ).pack(fill="x", pady=(0, 20))

        ctk.CTkButton(
            self.card_inner,
            text="🖱 Start Gaze Cursor",
            height=52,
            font=("Segoe UI", 16),
            command=self.run_realtime
        ).pack(fill="x")

    def show_results(self):
        self.clear_card()

        ctk.CTkLabel(
            self.card_inner,
            text="Calibration Results",
            font=("Segoe UI", 30, "bold")
        ).pack(pady=(0, 30))

        if os.path.exists(CALIB_FILE):
            data = np.load(CALIB_FILE)
            rmse = float(data["rmse"])

            quality = "GOOD" if rmse < 120 else "ACCEPTABLE" if rmse < 180 else "POOR"

            ctk.CTkLabel(
                self.card_inner,
                text=f"RMSE Error: {rmse:.1f} pixels",
                font=("Segoe UI", 18)
            ).pack(pady=10)

            ctk.CTkLabel(
                self.card_inner,
                text=f"Calibration Quality: {quality}",
                font=("Segoe UI", 18, "bold")
            ).pack(pady=20)

            ctk.CTkButton(
                self.card_inner,
                text="🔁 Re-Calibrate",
                height=46,
                font=("Segoe UI", 15),
                command=self.run_calibration
            ).pack(fill="x")

        else:
            ctk.CTkLabel(
                self.card_inner,
                text="No calibration found.\nRun calibration first.",
                font=("Segoe UI", 16)
            ).pack(pady=40)

    def show_settings(self):
        self.clear_card()

        ctk.CTkLabel(
            self.card_inner,
            text="Settings",
            font=("Segoe UI", 30, "bold")
        ).pack(pady=(0, 30))

        ctk.CTkOptionMenu(
            self.card_inner,
            values=["Light", "Dark"],
            command=lambda m: ctk.set_appearance_mode(m)
        ).pack(anchor="w")

    def show_about(self):
        self.clear_card()

        ctk.CTkLabel(
            self.card_inner,
            text="About / Help",
            font=("Segoe UI", 30, "bold")
        ).pack(pady=(0, 30))

        ctk.CTkLabel(
            self.card_inner,
            text="Hands-free cursor control using eye gaze.\nDesigned for accessibility.",
            font=("Segoe UI", 16),
            justify="left"
        ).pack(anchor="w")

    # ---------- ACTIONS ----------
    def run_calibration(self):
        subprocess.Popen([sys.executable, CALIB_SCRIPT])

    def run_realtime(self):
        subprocess.Popen([sys.executable, REALTIME_SCRIPT])


if __name__ == "__main__":
    app = GazeLauncher()
    app.mainloop()
