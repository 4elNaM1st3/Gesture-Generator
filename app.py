import os
import sys
import torch
import numpy as np
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import filedialog, messagebox
from model import Generator

class GestureApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Gesture Generator Pro")
        self.root.geometry("800x600")
        self.root.configure(bg="#1e1e1e")

        # Load Model
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = Generator(n_channels=1, n_classes=3)
        
        # Determine path to model (handling PyInstaller bundle path)
        if getattr(sys, 'frozen', False):
            base_path = sys._MEIPASS
        else:
            base_path = os.path.dirname(__file__)
        
        model_path = os.path.join(base_path, "gesture_generator_unet_based.pth")
        
        try:
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            self.model.to(self.device)
            self.model.eval()
        except Exception as e:
            messagebox.showerror("Error", f"Could not load model: {e}")

        self.setup_ui()

    def setup_ui(self):
        # Header
        header = tk.Label(self.root, text="Gesture Generator", font=("Helvetica", 24, "bold"), fg="#ffffff", bg="#1e1e1e")
        header.pack(pady=20)

        # Main container
        self.main_frame = tk.Frame(self.root, bg="#1e1e1e")
        self.main_frame.pack(expand=True, fill="both", padx=20, pady=20)

        # Image display area
        self.canvas_frame = tk.Frame(self.main_frame, bg="#1e1e1e")
        self.canvas_frame.pack(side="top", expand=True, fill="both")

        self.input_label = tk.Label(self.canvas_frame, text="Input Mask", fg="#aaaaaa", bg="#1e1e1e")
        self.input_label.grid(row=0, column=0, padx=10)
        
        self.output_label = tk.Label(self.canvas_frame, text="Generated Image", fg="#aaaaaa", bg="#1e1e1e")
        self.output_label.grid(row=0, column=1, padx=10)

        self.input_canvas = tk.Label(self.canvas_frame, width=300, height=300, bg="#2d2d2d", relief="flat")
        self.input_canvas.grid(row=1, column=0, padx=10, pady=10)

        self.output_canvas = tk.Label(self.canvas_frame, width=300, height=300, bg="#2d2d2d", relief="flat")
        self.output_canvas.grid(row=1, column=1, padx=10, pady=10)

        # Buttons
        self.btn_frame = tk.Frame(self.root, bg="#1e1e1e")
        self.btn_frame.pack(side="bottom", pady=30)

        self.upload_btn = tk.Button(self.btn_frame, text="Upload Mask", command=self.upload_image, 
                                   bg="#3d5afe", fg="white", font=("Helvetica", 12), padx=20, pady=10, borderwidth=0)
        self.upload_btn.pack(side="left", padx=10)

        self.generate_btn = tk.Button(self.btn_frame, text="Generate Gesture", command=self.generate, 
                                     bg="#00e676", fg="white", font=("Helvetica", 12), padx=20, pady=10, borderwidth=0)
        self.generate_btn.pack(side="left", padx=10)

    def upload_image(self):
        file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg *.png *.jpeg")])
        if file_path:
            self.mask_path = file_path
            img = Image.open(file_path).resize((300, 300))
            self.tk_input = ImageTk.PhotoImage(img)
            self.input_canvas.config(image=self.tk_input)

    def generate(self):
        if not hasattr(self, 'mask_path'):
            messagebox.showwarning("Warning", "Please upload a mask image first!")
            return

        try:
            # Preprocessing
            image = Image.open(self.mask_path)
            image = np.array(image.convert("L"))
            image = (image >= 128).astype(int)
            tensor_image = torch.tensor(image).unsqueeze(0).unsqueeze(0).float().to(self.device)

            with torch.no_grad():
                output = self.model(tensor_image)
                output_cpu = output.detach().cpu().squeeze().permute(1, 2, 0).numpy()
                output_cpu = (output_cpu.clip(0, 1) * 255).astype(np.uint8)

            # Display
            res_img = Image.fromarray(output_cpu).resize((300, 300))
            self.tk_output = ImageTk.PhotoImage(res_img)
            self.output_canvas.config(image=self.tk_output)
            
            # Save option
            save_path = self.mask_path.split(".")[0] + "_output.png"
            res_img.save(save_path)
            messagebox.showinfo("Success", f"Image generated and saved to {save_path}")

        except Exception as e:
            messagebox.showerror("Error", f"Generation failed: {e}")

if __name__ == "__main__":
    root = tk.Tk()
    app = GestureApp(root)
    root.mainloop()
