import os
import sys
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk, ImageFilter, ImageEnhance, ImageOps, ImageDraw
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

class ImprovedBackgroundRemover:
    def __init__(self):
        self.supported_formats = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']
        
    def remove_background_improved(self, input_path, output_path, model_name='u2net_human_seg',
                                 aggressive_shadow_removal=True, enhance_details=True, 
                                 smart_threshold=True):
        """Remove background with improved shadow and edge handling."""
        if not REMBG_AVAILABLE:
            raise ImportError("rembg library not installed. Please install with: pip install rembg")
        
        try:
            # Load and preprocess image
            original_img = Image.open(input_path).convert('RGB')
            preprocessed_img = self._smart_preprocess(original_img, enhance_details)
            
            # Convert to bytes for rembg
            from io import BytesIO
            img_bytes = BytesIO()
            preprocessed_img.save(img_bytes, format='PNG')
            img_bytes = img_bytes.getvalue()
            
            # Try multiple models for best result
            best_result = None
            models_to_try = [model_name]
            
            # Add complementary models
            if model_name != 'isnet-general-use':
                models_to_try.append('isnet-general-use')
            if model_name != 'u2net_human_seg':
                models_to_try.append('u2net_human_seg')
            
            for model in models_to_try[:2]:
                try:
                    session = new_session(model)
                    result = remove(img_bytes, session=session)
                    if best_result is None:
                        best_result = result
                    # Could implement quality scoring here
                except Exception as e:
                    print(f"Model {model} failed: {e}")
                    continue
            
            if best_result is None:
                return False, "All models failed"
            
            # Apply improved post-processing
            final_result = self._improved_post_process(
                img_bytes, best_result, original_img,
                aggressive_shadow_removal, smart_threshold
            )
            
            # Save result
            with open(output_path, 'wb') as f:
                f.write(final_result)
            
            return True, "Background removed with improved processing!"
            
        except Exception as e:
            return False, f"Error: {str(e)}"
    
    def _smart_preprocess(self, img, enhance_details):
        """Smart preprocessing based on image characteristics."""
        # Enhance contrast more aggressively for cartoon/anime images
        enhancer = ImageEnhance.Contrast(img)
        img = enhancer.enhance(1.3)
        
        # Boost saturation to help distinguish subject from background
        enhancer = ImageEnhance.Color(img)
        img = enhancer.enhance(1.2)
        
        if enhance_details:
            # Apply unsharp mask for better edge definition
            img = img.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))
            
            # Slight sharpening
            img = img.filter(ImageFilter.SHARPEN)
        
        return img
    
    def _improved_post_process(self, original_data, processed_data, original_img, 
                             aggressive_shadow_removal, smart_threshold):
        """Improved post-processing with better shadow and edge handling."""
        try:
            from io import BytesIO
            
            # Load images
            original_rgba = Image.open(BytesIO(original_data)).convert('RGBA')
            processed_img = Image.open(BytesIO(processed_data)).convert('RGBA')
            
            # Extract alpha channel (mask)
            alpha = processed_img.split()[-1]
            
            # Convert to numpy for advanced processing
            alpha_np = np.array(alpha).astype(np.float32)
            
            # Apply smart thresholding to clean up mask
            if smart_threshold:
                alpha_np = self._smart_threshold_mask(alpha_np)
            
            # Remove shadows and artifacts aggressively
            if aggressive_shadow_removal:
                alpha_np = self._remove_shadows_and_artifacts(alpha_np, original_img)
            
            # Enhance edges using advanced techniques
            alpha_np = self._enhance_mask_edges_improved(alpha_np)
            
            # Fill holes and clean up
            alpha_np = self._advanced_cleanup(alpha_np)
            
            # Apply center protection with smart weighting
            alpha_np = self._smart_center_protection(alpha_np)
            
            # Convert back to PIL image
            alpha_final = Image.fromarray(np.clip(alpha_np, 0, 255).astype(np.uint8))
            
            # Combine with original RGB channels
            rgb_channels = original_rgba.split()[:3]
            final_img = Image.merge('RGBA', rgb_channels + (alpha_final,))
            
            # Save to bytes
            output_buffer = BytesIO()
            final_img.save(output_buffer, format='PNG')
            return output_buffer.getvalue()
            
        except Exception as e:
            print(f"Improved post-processing failed: {e}")
            return processed_data
    
    def _smart_threshold_mask(self, alpha_np):
        """Apply smart thresholding to clean up the mask."""
        # Use Otsu's method for automatic threshold detection
        if CV2_AVAILABLE:
            alpha_uint8 = alpha_np.astype(np.uint8)
            _, threshold = cv2.threshold(alpha_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            # Apply threshold with some tolerance
            mask = alpha_np > (threshold * 0.7)  # 70% of Otsu threshold
            alpha_np = np.where(mask, alpha_np, 0)
        else:
            # Fallback: simple threshold
            alpha_np = np.where(alpha_np > 127, alpha_np, 0)
        
        return alpha_np
    
    def _remove_shadows_and_artifacts(self, alpha_np, original_img):
        """Aggressively remove shadows and background artifacts."""
        # Analyze original image to detect shadow areas
        img_array = np.array(original_img)
        
        # Convert to HSV for better shadow detection
        if CV2_AVAILABLE:
            hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
            
            # Detect shadow areas (low value, low saturation)
            shadow_mask = (hsv[:,:,2] < 150) & (hsv[:,:,1] < 100)  # Dark and desaturated areas
            
            # Reduce alpha in shadow areas
            alpha_np = np.where(shadow_mask, alpha_np * 0.3, alpha_np)
        
        # Remove edge artifacts
        alpha_np = self._remove_edge_artifacts(alpha_np)
        
        return alpha_np
    
    def _remove_edge_artifacts(self, alpha_np):
        """Remove artifacts around edges of the image."""
        h, w = alpha_np.shape
        
        # Create edge mask (pixels near image boundaries)
        edge_thickness = min(h, w) // 20  # Adaptive edge thickness
        edge_mask = np.zeros_like(alpha_np, dtype=bool)
        
        # Mark boundary regions
        edge_mask[:edge_thickness, :] = True  # Top
        edge_mask[-edge_thickness:, :] = True  # Bottom
        edge_mask[:, :edge_thickness] = True  # Left
        edge_mask[:, -edge_thickness:] = True  # Right
        
        # Reduce alpha in edge regions
        alpha_np = np.where(edge_mask, alpha_np * 0.5, alpha_np)
        
        return alpha_np
    
    def _enhance_mask_edges_improved(self, alpha_np):
        """Enhanced edge processing with better techniques."""
        if not CV2_AVAILABLE:
            return alpha_np
        
        alpha_uint8 = alpha_np.astype(np.uint8)
        
        # Apply bilateral filter for edge-preserving smoothing
        smoothed = cv2.bilateralFilter(alpha_uint8, 15, 80, 80)
        
        # Detect edges using Canny
        edges = cv2.Canny(smoothed, 50, 150)
        
        # Dilate edges slightly
        kernel = np.ones((3, 3), np.uint8)
        edges_dilated = cv2.dilate(edges, kernel, iterations=1)
        
        # Enhance areas with strong edges
        alpha_enhanced = np.where(edges_dilated > 0, smoothed * 1.1, smoothed)
        
        return alpha_enhanced.astype(np.float32)
    
    def _advanced_cleanup(self, alpha_np):
        """Advanced morphological cleanup."""
        if not CV2_AVAILABLE:
            return alpha_np
        
        alpha_uint8 = alpha_np.astype(np.uint8)
        
        # Remove small noise
        kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        cleaned = cv2.morphologyEx(alpha_uint8, cv2.MORPH_OPEN, kernel_small)
        
        # Fill holes in subject
        kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        filled = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel_large)
        
        # Final smoothing
        final = cv2.medianBlur(filled, 5)
        
        return final.astype(np.float32)
    
    def _smart_center_protection(self, alpha_np):
        """Smart center protection based on content analysis."""
        h, w = alpha_np.shape
        center_y, center_x = h // 2, w // 2
        
        # Create elliptical protection mask
        y, x = np.ogrid[:h, :w]
        
        # Adaptive ellipse size based on image dimensions
        radius_x = w * 0.3
        radius_y = h * 0.4
        
        ellipse_mask = ((x - center_x) / radius_x) ** 2 + ((y - center_y) / radius_y) ** 2 <= 1
        
        # Gaussian blur for smooth transition
        from scipy import ndimage
        if CV2_AVAILABLE:
            ellipse_smooth = cv2.GaussianBlur(ellipse_mask.astype(np.float32), (51, 51), 0)
        else:
            ellipse_smooth = ellipse_mask.astype(np.float32)
        
        # Apply center boost
        boost_factor = ellipse_smooth * 0.2  # 20% boost in center
        alpha_boosted = alpha_np + (boost_factor * 255)
        
        return np.clip(alpha_boosted, 0, 255)
    
    def is_supported_format(self, file_path):
        """Check if file format is supported."""
        return Path(file_path).suffix.lower() in self.supported_formats

class ImprovedBackgroundRemoverGUI:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Improved AI Background Remover")
        self.root.geometry("1000x700")
        
        self.bg_remover = ImprovedBackgroundRemover()
        self.current_image = None
        self.processed_image = None
        
        self.setup_ui()
    
    def setup_ui(self):
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Title
        title_frame = ttk.Frame(main_frame)
        title_frame.pack(fill=tk.X, pady=(0, 20))
        
        ttk.Label(title_frame, text="🎯 Improved AI Background Remover", 
                 font=("Arial", 18, "bold")).pack()
        ttk.Label(title_frame, text="Enhanced shadow removal and edge refinement", 
                 font=("Arial", 10), foreground="gray").pack()
        
        # Controls
        controls_frame = ttk.LabelFrame(main_frame, text="Processing Options", padding="15")
        controls_frame.pack(fill=tk.X, pady=10)
        
        # Model selection
        model_frame = ttk.Frame(controls_frame)
        model_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(model_frame, text="AI Model:", font=("Arial", 10, "bold")).pack(side=tk.LEFT, padx=(0, 10))
        
        self.model_var = tk.StringVar(value="isnet-general-use")
        models = ["isnet-general-use", "u2net_human_seg", "u2net", "silueta"]
        
        for model in models:
            ttk.Radiobutton(model_frame, text=model, variable=self.model_var, 
                           value=model).pack(side=tk.LEFT, padx=10)
        
        # Processing options
        options_frame = ttk.Frame(controls_frame)
        options_frame.pack(fill=tk.X, pady=10)
        
        self.aggressive_shadow_var = tk.BooleanVar(value=True)
        self.enhance_details_var = tk.BooleanVar(value=True)
        self.smart_threshold_var = tk.BooleanVar(value=True)
        
        ttk.Checkbutton(options_frame, text="🧹 Aggressive Shadow Removal", 
                       variable=self.aggressive_shadow_var).pack(side=tk.LEFT, padx=10)
        ttk.Checkbutton(options_frame, text="✨ Enhance Details", 
                       variable=self.enhance_details_var).pack(side=tk.LEFT, padx=10)
        ttk.Checkbutton(options_frame, text="🎯 Smart Thresholding", 
                       variable=self.smart_threshold_var).pack(side=tk.LEFT, padx=10)
        
        # Action buttons
        buttons_frame = ttk.Frame(controls_frame)
        buttons_frame.pack(fill=tk.X, pady=10)
        
        ttk.Button(buttons_frame, text="📁 Select Image", 
                  command=self.select_image).pack(side=tk.LEFT, padx=5)
        ttk.Button(buttons_frame, text="🚀 Process Image", 
                  command=self.process_image).pack(side=tk.LEFT, padx=5)
        ttk.Button(buttons_frame, text="💾 Save Result", 
                  command=self.save_image).pack(side=tk.LEFT, padx=5)
        
        # Image display
        image_frame = ttk.Frame(main_frame)
        image_frame.pack(fill=tk.BOTH, expand=True, pady=10)
        
        # Original image
        self.original_frame = ttk.LabelFrame(image_frame, text="Original Image", padding="10")
        self.original_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        self.original_label = ttk.Label(self.original_frame, text="No image selected\n\n📸 Click 'Select Image' to begin")
        self.original_label.pack(expand=True)
        
        # Processed image
        self.processed_frame = ttk.LabelFrame(image_frame, text="Processed Result", padding="10")
        self.processed_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5)
        self.processed_label = ttk.Label(self.processed_frame, text="Processed image will appear here\n\n🎯 Click 'Process Image' after selecting")
        self.processed_label.pack(expand=True)
        
        # Status and progress
        status_frame = ttk.Frame(main_frame)
        status_frame.pack(fill=tk.X, pady=5)
        
        self.status_var = tk.StringVar(value="Ready - Select an image to begin")
        ttk.Label(status_frame, textvariable=self.status_var, font=("Arial", 10)).pack()
        
        self.progress_bar = ttk.Progressbar(status_frame, mode='indeterminate')
        self.progress_bar.pack(fill=tk.X, pady=5)
        
        # Tips
        tips_frame = ttk.LabelFrame(main_frame, text="💡 Tips for Best Results", padding="10")
        tips_frame.pack(fill=tk.X, pady=5)
        
        tips_text = (
            "🧹 Aggressive Shadow Removal: Removes floor shadows and background artifacts\n"
            "✨ Enhance Details: Sharpens edges and preserves fine details like hair\n"
            "🎯 Smart Thresholding: Automatically finds optimal transparency cutoff\n"
            "🏆 Best Model: 'isnet-general-use' for highest quality, 'u2net_human_seg' for people"
        )
        ttk.Label(tips_frame, text=tips_text, justify=tk.LEFT, font=("Arial", 9)).pack(anchor=tk.W)
    
    def select_image(self):
        file_path = filedialog.askopenfilename(
            title="Select an image to process",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff *.webp"), ("All files", "*.*")]
        )
        
        if file_path and self.bg_remover.is_supported_format(file_path):
            self.current_image = file_path
            self.display_image(file_path, self.original_label)
            self.status_var.set(f"✅ Selected: {Path(file_path).name}")
        elif file_path:
            messagebox.showerror("Error", "Unsupported file format!")
    
    def display_image(self, image_path, label, max_size=(400, 400)):
        try:
            image = Image.open(image_path)
            image.thumbnail(max_size, Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(image)
            label.configure(image=photo, text="")
            label.image = photo
        except Exception as e:
            label.configure(text=f"Error loading image:\n{str(e)}")
    
    def process_image(self):
        if not self.current_image:
            messagebox.showerror("Error", "Please select an image first!")
            return
        
        def process():
            self.status_var.set("🔄 Processing with improved algorithms...")
            self.progress_bar.start()
            
            temp_output = Path(self.current_image).with_suffix('.png').with_name(
                Path(self.current_image).stem + "_improved_bg_removed.png"
            )
            
            success, message = self.bg_remover.remove_background_improved(
                self.current_image, str(temp_output), self.model_var.get(),
                aggressive_shadow_removal=self.aggressive_shadow_var.get(),
                enhance_details=self.enhance_details_var.get(),
                smart_threshold=self.smart_threshold_var.get()
            )
            
            self.progress_bar.stop()
            
            if success:
                self.processed_image = str(temp_output)
                self.display_image(str(temp_output), self.processed_label)
                self.status_var.set(f"✅ {message}")
            else:
                messagebox.showerror("Error", message)
                self.status_var.set(f"❌ Processing failed: {message}")
        
        threading.Thread(target=process, daemon=True).start()
    
    def save_image(self):
        if not self.processed_image:
            messagebox.showerror("Error", "No processed image to save!")
            return
        
        file_path = filedialog.asksaveasfilename(
            title="Save processed image",
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("JPEG files", "*.jpg")]
        )
        
        if file_path:
            try:
                import shutil
                shutil.copy2(self.processed_image, file_path)
                messagebox.showinfo("Success", f"💾 Image saved successfully!\n\n{file_path}")
                self.status_var.set(f"💾 Saved: {Path(file_path).name}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save image: {e}")

def main():
    app = ImprovedBackgroundRemoverGUI()
    app.root.mainloop()

if __name__ == "__main__":
    main()
