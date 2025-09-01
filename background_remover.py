import os
import sys
import argparse
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk, ImageFilter, ImageEnhance, ImageOps
import threading
import numpy as np

try:
    from rembg import remove, new_session
    import cv2
    CV2_AVAILABLE = True
    REMBG_AVAILABLE = True
except ImportError:
    try:
        from rembg import remove, new_session
        REMBG_AVAILABLE = True
        CV2_AVAILABLE = False
    except ImportError:
        REMBG_AVAILABLE = False
        CV2_AVAILABLE = False

class BackgroundRemover:
    def __init__(self):
        self.supported_formats = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']
        self.model_descriptions = {
            'u2net': 'General purpose - Best for most subjects',
            'u2net_human_seg': 'Optimized for people - Best for portraits',
            'u2netp': 'Lightweight - Faster processing',
            'silueta': 'High quality - More detailed edges',
            'isnet-general-use': 'Latest model - Superior quality'
        }
        
    def remove_background(self, input_path, output_path, model_name='u2net', enhance_edges=True, 
                         smooth_mask=True, feather_edges=2):
        """Remove background from an image using AI model with post-processing."""
        if not REMBG_AVAILABLE:
            raise ImportError("rembg library not installed. Please install with: pip install rembg")
        
        try:
            # Create a new session with specified model
            session = new_session(model_name)
            
            # Read input image
            with open(input_path, 'rb') as input_file:
                input_data = input_file.read()
            
            # Remove background
            output_data = remove(input_data, session=session)
            
            # Post-process the result for better quality
            if enhance_edges or smooth_mask or feather_edges > 0:
                output_data = self._post_process_result(input_data, output_data, 
                                                      enhance_edges, smooth_mask, feather_edges)
            
            # Save output image
            with open(output_path, 'wb') as output_file:
                output_file.write(output_data)
            
            return True, "Background removed successfully!"
            
        except Exception as e:
            return False, f"Error removing background: {str(e)}"
    
    def _post_process_result(self, original_data, processed_data, enhance_edges, smooth_mask, feather_edges):
        """Post-process the result to improve subject preservation."""
        try:
            from io import BytesIO
            
            # Load images
            original_img = Image.open(BytesIO(original_data)).convert('RGBA')
            processed_img = Image.open(BytesIO(processed_data)).convert('RGBA')
            
            # Extract alpha channel (mask)
            alpha = processed_img.split()[-1]
            
            # Apply post-processing to mask
            if smooth_mask:
                # Smooth the mask to reduce jagged edges
                alpha = alpha.filter(ImageFilter.GaussianBlur(radius=0.5))
            
            if feather_edges > 0:
                # Feather edges for smoother transitions
                alpha = alpha.filter(ImageFilter.GaussianBlur(radius=feather_edges))
                # Enhance contrast to maintain sharp edges where needed
                enhancer = ImageEnhance.Contrast(alpha)
                alpha = enhancer.enhance(1.2)
            
            if enhance_edges:
                # Enhance edges using morphological operations
                alpha = self._enhance_mask_edges(alpha)
            
            # Recombine with original RGB channels
            rgb_channels = original_img.split()[:3]
            final_img = Image.merge('RGBA', rgb_channels + (alpha,))
            
            # Save to bytes
            output_buffer = BytesIO()
            final_img.save(output_buffer, format='PNG')
            return output_buffer.getvalue()
            
        except Exception as e:
            print(f"Post-processing failed: {e}, using original result")
            return processed_data
    
    def _enhance_mask_edges(self, mask):
        """Enhance mask edges using image processing techniques."""
        try:
            # Convert to numpy array for OpenCV processing
            if CV2_AVAILABLE:
                mask_array = np.array(mask)
                
                # Apply morphological operations to clean up the mask
                kernel = np.ones((3,3), np.uint8)
                # Close small holes
                mask_array = cv2.morphologyEx(mask_array, cv2.MORPH_CLOSE, kernel)
                # Smooth edges
                mask_array = cv2.morphologyEx(mask_array, cv2.MORPH_OPEN, kernel)
                
                # Convert back to PIL Image
                return Image.fromarray(mask_array)
            else:
                # Fallback: use PIL filters
                mask = mask.filter(ImageFilter.MedianFilter(size=3))
                return mask
                
        except Exception:
            return mask
    
    def is_supported_format(self, file_path):
        """Check if file format is supported."""
        return Path(file_path).suffix.lower() in self.supported_formats
    
    def batch_process(self, input_folder, output_folder, model_name='u2net', progress_callback=None):
        """Process multiple images in a folder."""
        input_path = Path(input_folder)
        output_path = Path(output_folder)
        
        # Create output folder if it doesn't exist
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Find all supported image files
        image_files = []
        for ext in self.supported_formats:
            image_files.extend(list(input_path.glob(f'*{ext}')))
            image_files.extend(list(input_path.glob(f'*{ext.upper()}')))
        
        if not image_files:
            return False, "No supported image files found in the input folder."
        
        successful = 0
        failed = 0
        
        for i, img_file in enumerate(image_files):
            if progress_callback:
                progress_callback(i + 1, len(image_files), img_file.name)
            
            output_file = output_path / f"{img_file.stem}_no_bg.png"
            success, message = self.remove_background(str(img_file), str(output_file), model_name)
            
            if success:
                successful += 1
            else:
                failed += 1
                print(f"Failed to process {img_file.name}: {message}")
        
        return True, f"Processed {len(image_files)} images. Success: {successful}, Failed: {failed}"

class BackgroundRemoverGUI:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("AI Background Remover")
        self.root.geometry("800x600")
        
        self.bg_remover = BackgroundRemover()
        self.current_image = None
        self.processed_image = None
        
        self.setup_ui()
        
    def setup_ui(self):
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(4, weight=1)
        
        # Title
        title_label = ttk.Label(main_frame, text="AI Background Remover", 
                               font=("Arial", 16, "bold"))
        title_label.grid(row=0, column=0, columnspan=3, pady=(0, 20))
        
        # Model selection
        ttk.Label(main_frame, text="AI Model:").grid(row=1, column=0, sticky=tk.W, pady=5)
        self.model_var = tk.StringVar(value="u2net_human_seg")
        self.models = ["u2net_human_seg", "u2net", "isnet-general-use", "u2netp", "silueta"]
        model_combo = ttk.Combobox(main_frame, textvariable=self.model_var, 
                                  values=self.models,
                                  state="readonly", width=25)
        model_combo.grid(row=1, column=1, sticky=tk.W, pady=5)
        model_combo.bind('<<ComboboxSelected>>', self._on_model_change)
        
        # Model description
        self.model_desc_var = tk.StringVar(value="Optimized for people - Best for portraits")
        model_desc_label = ttk.Label(main_frame, textvariable=self.model_desc_var, 
                                   font=("Arial", 8), foreground="gray")
        model_desc_label.grid(row=1, column=2, sticky=tk.W, padx=10, pady=5)
        
        # Post-processing options
        options_frame = ttk.LabelFrame(main_frame, text="Enhancement Options", padding="5")
        options_frame.grid(row=2, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        
        self.enhance_edges_var = tk.BooleanVar(value=True)
        self.smooth_mask_var = tk.BooleanVar(value=True)
        self.feather_var = tk.IntVar(value=1)
        
        ttk.Checkbutton(options_frame, text="Enhance edges", 
                       variable=self.enhance_edges_var).grid(row=0, column=0, padx=5)
        ttk.Checkbutton(options_frame, text="Smooth mask", 
                       variable=self.smooth_mask_var).grid(row=0, column=1, padx=5)
        
        ttk.Label(options_frame, text="Edge feathering:").grid(row=0, column=2, padx=5)
        feather_scale = ttk.Scale(options_frame, from_=0, to=5, variable=self.feather_var, 
                                 orient='horizontal', length=100)
        feather_scale.grid(row=0, column=3, padx=5)
        ttk.Label(options_frame, textvariable=self.feather_var).grid(row=0, column=4, padx=5)
        
        # Buttons frame
        buttons_frame = ttk.Frame(main_frame)
        buttons_frame.grid(row=3, column=0, columnspan=3, pady=10)
        
        ttk.Button(buttons_frame, text="Select Image", 
                  command=self.select_image).pack(side=tk.LEFT, padx=5)
        ttk.Button(buttons_frame, text="Remove Background", 
                  command=self.remove_background).pack(side=tk.LEFT, padx=5)
        ttk.Button(buttons_frame, text="Try Different Model", 
                  command=self.try_different_models).pack(side=tk.LEFT, padx=5)
        ttk.Button(buttons_frame, text="Save Result", 
                  command=self.save_image).pack(side=tk.LEFT, padx=5)
        ttk.Button(buttons_frame, text="Batch Process", 
                  command=self.batch_process).pack(side=tk.LEFT, padx=5)
        
        # Image display frame
        image_frame = ttk.Frame(main_frame)
        image_frame.grid(row=4, column=0, columnspan=3, sticky=(tk.W, tk.E, tk.N, tk.S), pady=10)
        image_frame.columnconfigure(0, weight=1)
        image_frame.columnconfigure(1, weight=1)
        image_frame.rowconfigure(0, weight=1)
        
        # Original image
        self.original_frame = ttk.LabelFrame(image_frame, text="Original", padding="5")
        self.original_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5)
        self.original_label = ttk.Label(self.original_frame, text="No image selected")
        self.original_label.pack(expand=True)
        
        # Processed image
        self.processed_frame = ttk.LabelFrame(image_frame, text="Background Removed", padding="5")
        self.processed_frame.grid(row=0, column=1, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5)
        self.processed_label = ttk.Label(self.processed_frame, text="Process an image")
        self.processed_label.pack(expand=True)
        
        # Progress bar
        self.progress_var = tk.StringVar(value="Ready - Select an image to begin")
        self.progress_label = ttk.Label(main_frame, textvariable=self.progress_var)
        self.progress_label.grid(row=5, column=0, columnspan=3, pady=5)
        
        self.progress_bar = ttk.Progressbar(main_frame, mode='indeterminate')
        self.progress_bar.grid(row=6, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        
        # Tips frame
        tips_frame = ttk.LabelFrame(main_frame, text="💡 Tips for Better Results", padding="5")
        tips_frame.grid(row=7, column=0, columnspan=3, sticky=(tk.W, tk.E), pady=5)
        
        tips_text = (
            "• Use 'u2net_human_seg' for people/portraits\n"
            "• Use 'isnet-general-use' for best quality (if available)\n"
            "• Try 'Try Different Model' if results aren't good\n"
            "• Enable 'Enhance edges' for sharper cutouts\n"
            "• Increase edge feathering for smoother transitions"
        )
        ttk.Label(tips_frame, text=tips_text, font=("Arial", 8), justify=tk.LEFT).pack(anchor=tk.W)
        
    def select_image(self):
        file_path = filedialog.askopenfilename(
            title="Select an image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff *.webp"), ("All files", "*.*")]
        )
        
        if file_path:
            if not self.bg_remover.is_supported_format(file_path):
                messagebox.showerror("Error", "Unsupported file format!")
                return
                
            self.current_image = file_path
            self.display_image(file_path, self.original_label)
            self.progress_var.set(f"Selected: {Path(file_path).name} - Ready to process")
    
    def display_image(self, image_path, label, max_size=(300, 300)):
        try:
            # Open and resize image for display
            image = Image.open(image_path)
            image.thumbnail(max_size, Image.Resampling.LANCZOS)
            
            # Convert to PhotoImage
            photo = ImageTk.PhotoImage(image)
            label.configure(image=photo, text="")
            label.image = photo  # Keep a reference
            
        except Exception as e:
            label.configure(text=f"Error loading image: {str(e)}", image="")
    
    def remove_background(self):
        if not self.current_image:
            messagebox.showerror("Error", "Please select an image first!")
            return
            
        if not REMBG_AVAILABLE:
            messagebox.showerror("Error", 
                               "rembg library not installed!\n\n"
                               "Please install it using:\n"
                               "pip install rembg")
            return
        
        def process():
            self.progress_var.set("Removing background...")
            self.progress_bar.start()
            
            # Create temporary output file
            temp_output = Path(self.current_image).with_suffix('.png').with_name(
                Path(self.current_image).stem + "_no_bg.png"
            )
            
            success, message = self.bg_remover.remove_background(
                self.current_image, str(temp_output), self.model_var.get(),
                enhance_edges=self.enhance_edges_var.get(),
                smooth_mask=self.smooth_mask_var.get(),
                feather_edges=self.feather_var.get()
            )
            
            self.progress_bar.stop()
            
            if success:
                self.processed_image = str(temp_output)
                self.display_image(str(temp_output), self.processed_label)
                self.progress_var.set("Background removed successfully!")
            else:
                messagebox.showerror("Error", message)
                self.progress_var.set("Error removing background")
        
        # Run in separate thread to prevent UI freezing
        threading.Thread(target=process, daemon=True).start()
    
    def save_image(self):
        if not self.processed_image:
            messagebox.showerror("Error", "No processed image to save!")
            return
            
        file_path = filedialog.asksaveasfilename(
            title="Save processed image",
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("JPEG files", "*.jpg"), ("All files", "*.*")]
        )
        
        if file_path:
            try:
                # Copy processed image to selected location
                import shutil
                shutil.copy2(self.processed_image, file_path)
                messagebox.showinfo("Success", f"Image saved to: {file_path}")
                self.progress_var.set(f"Saved: {Path(file_path).name}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save image: {str(e)}")
    
    def batch_process(self):
        if not REMBG_AVAILABLE:
            messagebox.showerror("Error", 
                               "rembg library not installed!\n\n"
                               "Please install it using:\n"
                               "pip install rembg")
            return
        
        input_folder = filedialog.askdirectory(title="Select input folder with images")
        if not input_folder:
            return
            
        output_folder = filedialog.askdirectory(title="Select output folder")
        if not output_folder:
            return
        
        def process():
            def progress_callback(current, total, filename):
                self.progress_var.set(f"Processing {current}/{total}: {filename}")
                
            self.progress_bar.start()
            success, message = self.bg_remover.batch_process(
                input_folder, output_folder, self.model_var.get(), progress_callback
            )
            self.progress_bar.stop()
            
            if success:
                messagebox.showinfo("Batch Process Complete", message)
            else:
                messagebox.showerror("Batch Process Error", message)
            
            self.progress_var.set("Batch processing complete")
        
        threading.Thread(target=process, daemon=True).start()
    
    def _on_model_change(self, event=None):
        """Update model description when model is changed."""
        model = self.model_var.get()
        description = self.bg_remover.model_descriptions.get(model, "AI model for background removal")
        self.model_desc_var.set(description)
    
    def try_different_models(self):
        """Try processing with multiple models for comparison."""
        if not self.current_image:
            messagebox.showerror("Error", "Please select an image first!")
            return
            
        if not REMBG_AVAILABLE:
            messagebox.showerror("Error", 
                               "rembg library not installed!\n\n"
                               "Please install it using:\n"
                               "pip install rembg")
            return
        
        # Ask user which models to try
        dialog = ModelComparisonDialog(self.root, self.models)
        if dialog.result:
            selected_models = dialog.result
            
            def process():
                self.progress_var.set("Trying different models...")
                self.progress_bar.start()
                
                results = []
                for i, model in enumerate(selected_models):
                    self.progress_var.set(f"Testing model {i+1}/{len(selected_models)}: {model}")
                    
                    temp_output = Path(self.current_image).with_suffix('.png').with_name(
                        f"{Path(self.current_image).stem}_{model}_test.png"
                    )
                    
                    success, message = self.bg_remover.remove_background(
                        self.current_image, str(temp_output), model,
                        enhance_edges=self.enhance_edges_var.get(),
                        smooth_mask=self.smooth_mask_var.get(),
                        feather_edges=self.feather_var.get()
                    )
                    
                    if success:
                        results.append((model, str(temp_output)))
                
                self.progress_bar.stop()
                
                if results:
                    # Show comparison window
                    ComparisonWindow(self.root, self.current_image, results)
                    self.progress_var.set(f"Model comparison complete - {len(results)} models tested")
                else:
                    messagebox.showerror("Error", "No models were successful")
                    self.progress_var.set("Model comparison failed")
            
            threading.Thread(target=process, daemon=True).start()
    
    def run(self):
        if not REMBG_AVAILABLE:
            messagebox.showwarning("Warning", 
                                 "rembg library not installed!\n\n"
                                 "The GUI will open, but you need to install rembg first:\n"
                                 "pip install rembg")
        
        self.root.mainloop()

class ModelComparisonDialog:
    """Dialog for selecting models to compare."""
    def __init__(self, parent, available_models):
        self.result = None
        
        self.dialog = tk.Toplevel(parent)
        self.dialog.title("Select Models to Compare")
        self.dialog.geometry("400x300")
        self.dialog.transient(parent)
        self.dialog.grab_set()
        
        # Center the dialog
        self.dialog.geometry("+%d+%d" % (parent.winfo_rootx() + 50, parent.winfo_rooty() + 50))
        
        frame = ttk.Frame(self.dialog, padding="10")
        frame.pack(fill=tk.BOTH, expand=True)
        
        ttk.Label(frame, text="Select models to test:", font=("Arial", 12, "bold")).pack(pady=(0, 10))
        
        self.model_vars = {}
        for model in available_models:
            var = tk.BooleanVar(value=True if model in ['u2net_human_seg', 'u2net'] else False)
            self.model_vars[model] = var
            ttk.Checkbutton(frame, text=f"{model}", variable=var).pack(anchor=tk.W, pady=2)
        
        button_frame = ttk.Frame(frame)
        button_frame.pack(pady=(20, 0))
        
        ttk.Button(button_frame, text="Compare", command=self._compare).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Cancel", command=self._cancel).pack(side=tk.LEFT, padx=5)
        
        # Wait for dialog to close
        self.dialog.wait_window()
    
    def _compare(self):
        selected = [model for model, var in self.model_vars.items() if var.get()]
        if selected:
            self.result = selected
        self.dialog.destroy()
    
    def _cancel(self):
        self.dialog.destroy()

class ComparisonWindow:
    """Window for comparing results from different models."""
    def __init__(self, parent, original_image, results):
        self.window = tk.Toplevel(parent)
        self.window.title("Model Comparison Results")
        self.window.geometry("1000x600")
        
        main_frame = ttk.Frame(self.window, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        ttk.Label(main_frame, text="Compare Results from Different Models", 
                 font=("Arial", 14, "bold")).pack(pady=(0, 10))
        
        # Create scrollable frame
        canvas = tk.Canvas(main_frame)
        scrollbar = ttk.Scrollbar(main_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        # Display original image
        orig_frame = ttk.LabelFrame(scrollable_frame, text="Original Image", padding="5")
        orig_frame.pack(pady=5, fill=tk.X)
        
        orig_label = ttk.Label(orig_frame)
        orig_label.pack()
        self._display_image(original_image, orig_label, (200, 200))
        
        # Display results
        for i, (model, result_path) in enumerate(results):
            result_frame = ttk.LabelFrame(scrollable_frame, text=f"Model: {model}", padding="5")
            result_frame.pack(pady=5, fill=tk.X)
            
            result_label = ttk.Label(result_frame)
            result_label.pack(side=tk.LEFT)
            self._display_image(result_path, result_label, (200, 200))
            
            # Add use button
            def use_result(path=result_path, model_name=model):
                self._use_result(parent, path, model_name)
            
            ttk.Button(result_frame, text="Use This Result", 
                      command=use_result).pack(side=tk.RIGHT, padx=10)
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
    
    def _display_image(self, image_path, label, max_size):
        try:
            image = Image.open(image_path)
            image.thumbnail(max_size, Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(image)
            label.configure(image=photo)
            label.image = photo
        except Exception as e:
            label.configure(text=f"Error: {e}")
    
    def _use_result(self, parent, result_path, model_name):
        # Update the main window with this result
        if hasattr(parent, 'processed_image'):
            parent.processed_image = result_path
            parent.display_image(result_path, parent.processed_label)
            parent.progress_var.set(f"Using result from {model_name}")
            parent.model_var.set(model_name)
        
        self.window.destroy()

def main():
    parser = argparse.ArgumentParser(description="AI Background Remover")
    parser.add_argument("--input", "-i", help="Input image file")
    parser.add_argument("--output", "-o", help="Output image file")
    parser.add_argument("--model", "-m", default="u2net", 
                       choices=["u2net", "u2net_human_seg", "u2netp", "silueta"],
                       help="AI model to use")
    parser.add_argument("--batch", "-b", help="Batch process folder")
    parser.add_argument("--batch-output", help="Batch output folder")
    parser.add_argument("--gui", action="store_true", help="Launch GUI")
    
    args = parser.parse_args()
    
    # If no arguments or --gui specified, launch GUI
    if len(sys.argv) == 1 or args.gui:
        app = BackgroundRemoverGUI()
        app.run()
        return
    
    # Command line processing
    bg_remover = BackgroundRemover()
    
    if args.batch:
        if not args.batch_output:
            print("Error: --batch-output is required when using --batch")
            return
            
        print(f"Batch processing folder: {args.batch}")
        print(f"Output folder: {args.batch_output}")
        print(f"Using model: {args.model}")
        
        success, message = bg_remover.batch_process(args.batch, args.batch_output, args.model)
        print(message)
        
    elif args.input and args.output:
        print(f"Processing: {args.input}")
        print(f"Output: {args.output}")
        print(f"Using model: {args.model}")
        
        if not bg_remover.is_supported_format(args.input):
            print("Error: Unsupported file format!")
            return
            
        success, message = bg_remover.remove_background(args.input, args.output, args.model)
        print(message)
        
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
