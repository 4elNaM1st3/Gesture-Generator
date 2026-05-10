import os
import sys
import torch
import numpy as np
from PIL import Image, ImageTk, ImageOps
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from model import Generator

# Soft, harmonious color palette (macOS Dark Mode inspired)
BG_COLOR = "#1E1E24"          # Soft dark gray/blue
PANEL_COLOR = "#2B2B36"       # Slightly lighter for panels
ACCENT_COLOR = "#82AAFF"      # Soft pleasant blue
ACCENT_HOVER = "#93B8FF"
DANGER_COLOR = "#FF6B6B"      # Soft red
DANGER_HOVER = "#FF8787"
TEXT_PRIMARY = "#F0F0F5"
TEXT_SECONDARY = "#9AA0A6"

class CustomButton(tk.Frame):
    def __init__(self, parent, text, command, bg_color, hover_color, fg_color, font, **kwargs):
        super().__init__(parent, bg=bg_color, **kwargs)
        self.command = command
        self.bg_color = bg_color
        self.hover_color = hover_color
        self.state = "normal"
        
        self.label = tk.Label(self, text=text, bg=bg_color, fg=fg_color, font=font, cursor="hand2")
        self.label.pack(expand=True, fill="both", padx=20, pady=10)
        
        self.label.bind("<Enter>", self.on_hover)
        self.label.bind("<Leave>", self.on_leave)
        self.label.bind("<Button-1>", self.on_click)
        self.bind("<Enter>", self.on_hover)
        self.bind("<Leave>", self.on_leave)
        self.bind("<Button-1>", self.on_click)

    def on_hover(self, e):
        if self.state == "normal":
            self.configure(bg=self.hover_color)
            self.label.configure(bg=self.hover_color)

    def on_leave(self, e):
        if self.state == "normal":
            self.configure(bg=self.bg_color)
            self.label.configure(bg=self.bg_color)

    def on_click(self, e):
        if self.state == "normal" and self.command:
            self.command()
            
    def set_state(self, state):
        self.state = state
        if state == "disabled":
            self.configure(bg="#3C3C4A")
            self.label.configure(bg="#3C3C4A", fg="#6A6A7A", cursor="arrow")
        else:
            self.configure(bg=self.bg_color)
            self.label.configure(bg=self.bg_color, fg=TEXT_PRIMARY, cursor="hand2")


class GestureApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Gesture AI Studio")
        self.root.geometry("1280x800")
        self.root.configure(bg=BG_COLOR)

        self.main_font = ("Helvetica Neue", "Helvetica", "Arial")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = Generator(n_channels=1, n_classes=3)
        
        if getattr(sys, 'frozen', False):
            base_path = sys._MEIPASS
        else:
            base_path = os.path.dirname(os.path.abspath(__file__))
        
        self.project_path = base_path
        model_path = os.path.join(base_path, "gesture_generator_unet_based.pth")
        
        try:
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            self.model.to(self.device)
            self.model.eval()
        except Exception as e:
            print(f"Model warning: {e}")

        self.setup_ui()
        self.refresh_mask_list()

    def setup_ui(self):
        # Header
        header = tk.Frame(self.root, bg=BG_COLOR)
        header.pack(fill="x", side="top", pady=20)
        tk.Label(header, text="Gesture AI Studio", font=(self.main_font[0], 24), 
                 fg=TEXT_PRIMARY, bg=BG_COLOR).pack()

        # Main Layout
        self.main_container = tk.Frame(self.root, bg=BG_COLOR)
        self.main_container.pack(expand=True, fill="both", padx=30, pady=(0, 30))

        # --- SIDEBAR ---
        self.sidebar = tk.Frame(self.main_container, bg=PANEL_COLOR, width=280)
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)
        
        tk.Label(self.sidebar, text="Library", font=(self.main_font[0], 12), 
                 fg=TEXT_SECONDARY, bg=PANEL_COLOR).pack(pady=(20, 10), anchor="w", padx=20)
        
        # Listbox with clean styling
        list_frame = tk.Frame(self.sidebar, bg=PANEL_COLOR)
        list_frame.pack(expand=True, fill="both", padx=10)
        
        self.mask_listbox = tk.Listbox(list_frame, bg=PANEL_COLOR, fg=TEXT_PRIMARY, 
                                      font=(self.main_font[0], 12), borderwidth=0, 
                                      highlightthickness=0, selectborderwidth=0,
                                      selectbackground="#3A3A4A", selectforeground=ACCENT_COLOR)
        self.mask_listbox.pack(expand=True, fill="both", padx=10, pady=5)
        self.mask_listbox.bind('<<ListboxSelect>>', self.on_mask_select)

        # Sidebar Buttons (Using Custom Label-based Buttons for Mac compatibility)
        side_btn_frame = tk.Frame(self.sidebar, bg=PANEL_COLOR, pady=20)
        side_btn_frame.pack(fill="x", padx=20)

        self.refresh_btn = CustomButton(side_btn_frame, "Refresh List", self.refresh_mask_list,
                                       bg_color="#3C3C4A", hover_color="#4A4A5A", 
                                       fg_color=TEXT_PRIMARY, font=(self.main_font[0], 11))
        self.refresh_btn.pack(fill="x", pady=5)
        
        self.delete_btn = CustomButton(side_btn_frame, "Delete Selected", self.delete_file,
                                      bg_color=DANGER_COLOR, hover_color=DANGER_HOVER, 
                                      fg_color=TEXT_PRIMARY, font=(self.main_font[0], 11))
        self.delete_btn.pack(fill="x", pady=5)
        self.delete_btn.set_state("disabled")

        # --- CONTENT AREA ---
        self.content = tk.Frame(self.main_container, bg=BG_COLOR)
        self.content.pack(side="right", expand=True, fill="both", padx=(30, 0))

        # Visual Slots Container
        self.viz_container = tk.Frame(self.content, bg=BG_COLOR)
        self.viz_container.pack(expand=True, fill="both")

        self.input_slot = self.create_slot(self.viz_container, "Original Mask", 0)
        self.binary_slot = self.create_slot(self.viz_container, "AI Interpretation", 1)
        self.output_slot = self.create_slot(self.viz_container, "Generated Result", 2)

        # Bottom Action Area
        self.bottom_frame = tk.Frame(self.content, bg=BG_COLOR)
        self.bottom_frame.pack(side="bottom", fill="x")

        self.status_var = tk.StringVar(value="Select an image from the library")
        tk.Label(self.bottom_frame, textvariable=self.status_var, fg=TEXT_SECONDARY, 
                 bg=BG_COLOR, font=(self.main_font[0], 12)).pack(pady=(0, 15))

        self.gen_btn = CustomButton(self.bottom_frame, "Generate Gesture", self.generate,
                                   bg_color=ACCENT_COLOR, hover_color=ACCENT_HOVER, 
                                   fg_color="#12121A", font=(self.main_font[0], 14, "bold"))
        self.gen_btn.pack(pady=(0, 10))
        self.gen_btn.set_state("disabled")

    def create_slot(self, parent, title, col):
        frame = tk.Frame(parent, bg=BG_COLOR)
        frame.place(relx=col*0.333, rely=0.0, relwidth=0.31, relheight=0.95)
        
        tk.Label(frame, text=title, font=(self.main_font[0], 11), fg=TEXT_SECONDARY, bg=BG_COLOR).pack(pady=(0, 10))
        
        # Soft rounded-like border effect using a slightly lighter panel color
        img_container = tk.Frame(frame, bg=PANEL_COLOR, padx=1, pady=1)
        img_container.pack(expand=True, fill="both")
        
        canvas = tk.Label(img_container, bg=PANEL_COLOR)
        canvas.pack(expand=True, fill="both")
        return canvas

    def refresh_mask_list(self):
        self.mask_listbox.delete(0, tk.END)
        extensions = ('.png', '.jpg', '.jpeg', '.bmp')
        try:
            files = [f for f in os.listdir(self.project_path) if f.lower().endswith(extensions)]
            for f in sorted(files):
                self.mask_listbox.insert(tk.END, f)
        except Exception as e:
            print(f"Error: {e}")

    def on_mask_select(self, event):
        selection = self.mask_listbox.curselection()
        if not selection: 
            self.delete_btn.set_state("disabled")
            return
        
        filename = self.mask_listbox.get(selection[0])
        self.selected_path = os.path.join(self.project_path, filename)
        
        try:
            img = Image.open(self.selected_path)
            self.tk_input = ImageTk.PhotoImage(self.resize_to_fit(img))
            self.input_slot.config(image=self.tk_input)
            
            binary = ImageOps.grayscale(img).point(lambda x: 0 if x < 128 else 255, '1').convert("RGB")
            self.tk_binary = ImageTk.PhotoImage(self.resize_to_fit(binary))
            self.binary_slot.config(image=self.tk_binary)
            
            self.gen_btn.set_state("normal")
            self.delete_btn.set_state("normal")
            self.status_var.set(f"Selected: {filename}")
        except:
            self.status_var.set("Error loading file")

    def resize_to_fit(self, img):
        return img.resize((320, 320), Image.Resampling.LANCZOS)

    def delete_file(self):
        if not hasattr(self, 'selected_path'): return
        
        filename = os.path.basename(self.selected_path)
        if messagebox.askyesno("Confirm", f"Delete {filename}?"):
            try:
                os.remove(self.selected_path)
                self.refresh_mask_list()
                self.input_slot.config(image='')
                self.binary_slot.config(image='')
                self.output_slot.config(image='')
                self.gen_btn.set_state("disabled")
                self.delete_btn.set_state("disabled")
                self.status_var.set("File deleted.")
            except Exception as e:
                messagebox.showerror("Error", str(e))

    def generate(self):
        if getattr(self.gen_btn, 'state', 'normal') == 'disabled': return
        if not hasattr(self, 'selected_path'): return

        self.status_var.set("Processing...")
        self.root.update_idletasks()

        try:
            image = Image.open(self.selected_path)
            image_array = np.array(image.convert("L"))
            image_array = (image_array >= 128).astype(int)
            tensor = torch.tensor(image_array).unsqueeze(0).unsqueeze(0).float().to(self.device)

            with torch.no_grad():
                output = self.model(tensor)
                output_cpu = output.detach().cpu().squeeze().permute(1, 2, 0).numpy()
                output_cpu = (output_cpu.clip(0, 1) * 255).astype(np.uint8)

            res_img = Image.fromarray(output_cpu)
            self.tk_output = ImageTk.PhotoImage(self.resize_to_fit(res_img))
            self.output_slot.config(image=self.tk_output)
            
            save_name = f"result_{os.path.basename(self.selected_path)}"
            res_img.save(os.path.join(self.project_path, save_name))
            self.status_var.set(f"Saved: {save_name}")
            self.refresh_mask_list()

        except Exception as e:
            messagebox.showerror("Error", str(e))
            self.status_var.set("Failed")

if __name__ == "__main__":
    root = tk.Tk()
    app = GestureApp(root)
    root.mainloop()
