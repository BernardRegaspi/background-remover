import os
import sys
import argparse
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

class AdvancedBackgroundRemover:
    def __init__(self):
        self.supported_formats = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp']
        self.model_descriptions = {
            'u2net': 'General purpose - Good for objects and people',
            'u2net_human_seg': 'People focused - Best for portraits and humans',
            'u2netp': 'Lightweight - Faster but less accurate',
            'silueta': 'High quality - Detailed edges, slower',
            'isnet-general-use': 'Latest model - Best overall quality'
        }
        
    def preprocess_image(self, image_path, enhance_contrast=True, sharpen=True):
        """Preprocess image to improve AI model performance."""
        try:
            img = Image.open(image_path).convert('RGB')
            
            if enhance_contrast:
                # Enhance contrast to help AI distinguish subject from background
                enhancer = ImageEnhance.Contrast(img)
                img = enhancer.enhance(1.2)
                
                # Enhance color saturation
                enhancer = ImageEnhance.Color(img)
                img = enhancer.enhance(1.1)
            
            if sharpen:
                # Sharpen edges to help AI detect boundaries
                img = img.filter(ImageFilter.UnsharpMask(radius=1, percent=100, threshold=3))
            
            return img
            
        except Exception as e:
            print(f"Preprocessing failed: {e}")
            return Image.open(image_path).convert('RGB')
    
    def remove_background_with_protection(self, input_path, output_path, model_name='u2net_human_seg', 
                                        protect_center=True, multiple_passes=True, refine_edges=True):
        """Remove background with advanced subject protection."""
        if not REMBG_AVAILABLE:
            raise ImportError("rembg library not installed. Please install with: pip install rembg")
        
        try:
            # Preprocess image
            preprocessed_img = self.preprocess_image(input_path)
            
            # Convert to bytes for rembg
            from io import BytesIO
            img_bytes = BytesIO()
            preprocessed_img.save(img_bytes, format='PNG')
            img_bytes = img_bytes.getvalue()
            
            if multiple_passes:
                # Try multiple models and combine results
                results = []
                models_to_try = [model_name]
                
                # Add fallback models
                if model_name != 'u2net_human_seg':
                    models_to_try.append('u2net_human_seg')
                if model_name != 'u2net':
                    models_to_try.append('u2net')
                
                for model in models_to_try[:2]:  # Limit to 2 models to avoid too much processing
                    try:
                        session = new_session(model)
                        result = remove(img_bytes, session=session)
                        results.append(result)
                    except Exception as e:
                        print(f"Model {model} failed: {e}")
                        continue
                
                if results:
                    # Use the best result (first successful one, as they're ordered by preference)
                    output_data = results[0]
                else:
                    return False, "All models failed"
            else:
                # Single model approach
                session = new_session(model_name)
                output_data = remove(img_bytes, session=session)
            
            # Advanced post-processing
            output_data = self._advanced_post_process(
                img_bytes, output_data, protect_center, refine_edges
            )
            
            # Save result
            with open(output_path, 'wb') as f:
                f.write(output_data)
            
            return True, "Background removed with advanced protection!"
            
        except Exception as e:
            return False, f"Error: {str(e)}"
    
    def _advanced_post_process(self, original_data, processed_data, protect_center, refine_edges):
        """Advanced post-processing to protect subject and refine edges."""
        try:
            from io import BytesIO
            
            # Load images
            original_img = Image.open(BytesIO(original_data)).convert('RGBA')
            processed_img = Image.open(BytesIO(processed_data)).convert('RGBA')
            
            # Extract alpha channel (mask)
            alpha = processed_img.split()[-1]
            
            if protect_center:
                alpha = self._protect_center_subject(alpha, original_img)
            
            if refine_edges:
                alpha = self._refine_mask_edges(alpha)
            
            # Fill small holes in the subject
            alpha = self._fill_subject_holes(alpha)
            
            # Apply morphological operations to clean up mask
            if CV2_AVAILABLE:
                alpha = self._morphological_cleanup(alpha)
            
            # Combine with original RGB
            rgb_channels = original_img.split()[:3]
            final_img = Image.merge('RGBA', rgb_channels + (alpha,))
            
            # Save to bytes
            output_buffer = BytesIO()
            final_img.save(output_buffer, format='PNG')
            return output_buffer.getvalue()
            
        except Exception as e:
            print(f"Advanced post-processing failed: {e}")
            return processed_data
    
    def _protect_center_subject(self, alpha, original_img):
        """Protect the center area where subject is likely to be."""
        width, height = alpha.size
        center_x, center_y = width // 2, height // 2
        
        # Create a mask for the center region (elliptical)
        center_mask = Image.new('L', (width, height), 0)
        draw = ImageDraw.Draw(center_mask)
        
        # Draw ellipse covering center 60% of image
        margin_x, margin_y = int(width * 0.2), int(height * 0.2)
        draw.ellipse([margin_x, margin_y, width - margin_x, height - margin_y], fill=255)
        
        # Blur the center mask for smooth transition
        center_mask = center_mask.filter(ImageFilter.GaussianBlur(radius=20))
        
        # Convert to numpy for processing
        alpha_np = np.array(alpha)
        center_np = np.array(center_mask)
        
        # Boost alpha values in center region
        center_boost = (center_np / 255.0) * 0.3  # 30% boost in center
        alpha_np = np.clip(alpha_np + (center_boost * 255), 0, 255).astype(np.uint8)
        
        return Image.fromarray(alpha_np)
    
    def _refine_mask_edges(self, alpha):
        """Refine mask edges using gradient-based techniques."""
        if not CV2_AVAILABLE:
            return alpha.filter(ImageFilter.SMOOTH)
        
        alpha_cv = np.array(alpha)
        
        # Apply bilateral filter to smooth while preserving edges
        alpha_cv = cv2.bilateralFilter(alpha_cv, 9, 75, 75)
        
        # Use gradient information to enhance edges
        grad_x = cv2.Sobel(alpha_cv, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(alpha_cv, cv2.CV_64F, 0, 1, ksize=3)
        gradient = np.sqrt(grad_x**2 + grad_y**2)
        
        # Normalize gradient
        gradient = np.clip(gradient / gradient.max() * 255, 0, 255).astype(np.uint8)
        
        # Enhance areas with strong gradients (likely edges)
        enhanced = cv2.addWeighted(alpha_cv, 0.8, gradient, 0.2, 0)
        
        return Image.fromarray(enhanced)
    
    def _fill_subject_holes(self, alpha):
        """Fill small holes in the subject mask."""
        if not CV2_AVAILABLE:
            return alpha.filter(ImageFilter.MedianFilter(size=3))
        
        alpha_cv = np.array(alpha)
        
        # Morphological closing to fill holes
        kernel = np.ones((5, 5), np.uint8)
        alpha_cv = cv2.morphologyEx(alpha_cv, cv2.MORPH_CLOSE, kernel)
        
        # Fill holes using contour detection
        contours, _ = cv2.findContours(alpha_cv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Fill contours (subjects)
        mask_filled = np.zeros_like(alpha_cv)
        cv2.drawContours(mask_filled, contours, -1, 255, -1)
        
        # Combine original and filled mask
        result = cv2.bitwise_or(alpha_cv, mask_filled)
        
        return Image.fromarray(result)
    
    def _morphological_cleanup(self, alpha):
        """Clean up mask using morphological operations."""
        alpha_cv = np.array(alpha)
        
        # Remove noise
        kernel_small = np.ones((3, 3), np.uint8)
        alpha_cv = cv2.morphologyEx(alpha_cv, cv2.MORPH_OPEN, kernel_small)
        
        # Close gaps
        kernel_med = np.ones((5, 5), np.uint8)
        alpha_cv = cv2.morphologyEx(alpha_cv, cv2.MORPH_CLOSE, kernel_med)
        
        return Image.fromarray(alpha_cv)
    
    def create_manual_mask(self, image_path, rough_selection_points):
        """Create a rough mask from user selection points."""
        img = Image.open(image_path)
        mask = Image.new('L', img.size, 0)
        draw = ImageDraw.Draw(mask)
        
        if len(rough_selection_points) > 2:
            # Draw polygon from points
            draw.polygon(rough_selection_points, fill=255)
        
        return mask
    
    def combine_masks(self, ai_mask, manual_mask, blend_factor=0.7):
        """Combine AI-generated mask with manual mask."""
        ai_np = np.array(ai_mask).astype(float) / 255.0
        manual_np = np.array(manual_mask).astype(float) / 255.0
        
        # Weighted combination
        combined = (ai_np * blend_factor + manual_np * (1 - blend_factor))
        combined = np.clip(combined * 255, 0, 255).astype(np.uint8)
        
        return Image.fromarray(combined)
    
    def is_supported_format(self, file_path):
        """Check if file format is supported."""
        return Path(file_path).suffix.lower() in self.supported_formats

class AdvancedBackgroundRemoverGUI:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Advanced AI Background Remover")
        self.root.geometry("900x700")
        
        self.bg_remover = AdvancedBackgroundRemover()
        self.current_image = None
        self.processed_image = None
        
        self.setup_ui()
        
    def setup_ui(self):
        # Main frame with notebook (tabs)
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        notebook = ttk.Notebook(main_frame)
        notebook.pack(fill=tk.BOTH, expand=True)
        
        # Tab 1: Basic Processing
        self.basic_tab = ttk.Frame(notebook)
        notebook.add(self.basic_tab, text="Basic Processing")
        self.setup_basic_tab()
        
        # Tab 2: Advanced Options
        self.advanced_tab = ttk.Frame(notebook)
        notebook.add(self.advanced_tab, text="Advanced Protection")
        self.setup_advanced_tab()
        
        # Tab 3: Manual Refinement
        self.manual_tab = ttk.Frame(notebook)
        notebook.add(self.manual_tab, text="Manual Refinement")
        self.setup_manual_tab()
    
    def setup_basic_tab(self):
        # Title
        ttk.Label(self.basic_tab, text="Advanced AI Background Remover", 
                 font=("Arial", 16, "bold")).pack(pady=(0, 20))
        
        # Model selection
        model_frame = ttk.LabelFrame(self.basic_tab, text="AI Model Selection", padding="10")
        model_frame.pack(fill=tk.X, pady=5)
        
        self.model_var = tk.StringVar(value="u2net_human_seg")
        models = ["u2net_human_seg", "u2net", "isnet-general-use", "u2netp", "silueta"]
        
        for i, model in enumerate(models):
            ttk.Radiobutton(model_frame, text=f"{model}", 
                           variable=self.model_var, value=model).grid(row=i//3, column=i%3, sticky=tk.W, padx=5, pady=2)
        
        # Basic controls
        controls_frame = ttk.LabelFrame(self.basic_tab, text="Basic Controls", padding="10")
        controls_frame.pack(fill=tk.X, pady=5)
        
        ttk.Button(controls_frame, text="📁 Select Image", 
                  command=self.select_image).pack(side=tk.LEFT, padx=5)
        ttk.Button(controls_frame, text="🎯 Remove Background", 
                  command=self.basic_remove_background).pack(side=tk.LEFT, padx=5)
        ttk.Button(controls_frame, text="💾 Save Result", 
                  command=self.save_image).pack(side=tk.LEFT, padx=5)
        
        # Image display
        self.setup_image_display(self.basic_tab)
        
        # Status
        self.basic_status_var = tk.StringVar(value="Ready - Select an image to begin")
        ttk.Label(self.basic_tab, textvariable=self.basic_status_var).pack(pady=5)
        
        self.basic_progress = ttk.Progressbar(self.basic_tab, mode='indeterminate')
        self.basic_progress.pack(fill=tk.X, pady=5)
    
    def setup_advanced_tab(self):
        # Advanced options
        ttk.Label(self.advanced_tab, text="Advanced Subject Protection", 
                 font=("Arial", 14, "bold")).pack(pady=(0, 10))
        
        # Protection options
        protection_frame = ttk.LabelFrame(self.advanced_tab, text="Subject Protection Options", padding="10")
        protection_frame.pack(fill=tk.X, pady=5)
        
        self.protect_center_var = tk.BooleanVar(value=True)
        self.multiple_passes_var = tk.BooleanVar(value=True)
        self.refine_edges_var = tk.BooleanVar(value=True)
        self.enhance_contrast_var = tk.BooleanVar(value=True)
        
        ttk.Checkbutton(protection_frame, text="🛡️ Protect Center Subject", 
                       variable=self.protect_center_var).pack(anchor=tk.W, pady=2)
        ttk.Checkbutton(protection_frame, text="🔄 Multiple Model Passes", 
                       variable=self.multiple_passes_var).pack(anchor=tk.W, pady=2)
        ttk.Checkbutton(protection_frame, text="✨ Refine Edges", 
                       variable=self.refine_edges_var).pack(anchor=tk.W, pady=2)
        ttk.Checkbutton(protection_frame, text="🔆 Enhance Contrast", 
                       variable=self.enhance_contrast_var).pack(anchor=tk.W, pady=2)
        
        # Advanced processing button
        ttk.Button(protection_frame, text="🚀 Advanced Processing", 
                  command=self.advanced_remove_background,
                  style="Accent.TButton").pack(pady=10)
        
        # Tips
        tips_frame = ttk.LabelFrame(self.advanced_tab, text="💡 Advanced Tips", padding="10")
        tips_frame.pack(fill=tk.X, pady=5)
        
        tips_text = (
            "🛡️ Protect Center Subject: Boosts opacity in center where subject likely is\n"
            "🔄 Multiple Model Passes: Tries different AI models for better results\n"
            "✨ Refine Edges: Uses gradient detection to improve edge quality\n"
            "🔆 Enhance Contrast: Preprocesses image to help AI distinguish subject\n\n"
            "💡 If subject is still being erased, try the Manual Refinement tab!"
        )
        ttk.Label(tips_frame, text=tips_text, justify=tk.LEFT, font=("Arial", 9)).pack(anchor=tk.W)
    
    def setup_manual_tab(self):
        ttk.Label(self.manual_tab, text="Manual Mask Refinement", 
                 font=("Arial", 14, "bold")).pack(pady=(0, 10))
        
        # Manual tools
        manual_frame = ttk.LabelFrame(self.manual_tab, text="Manual Tools", padding="10")
        manual_frame.pack(fill=tk.X, pady=5)
        
        ttk.Button(manual_frame, text="🖊️ Draw Subject Outline", 
                  command=self.start_manual_selection).pack(side=tk.LEFT, padx=5)
        ttk.Button(manual_frame, text="🔧 Fix AI Mistakes", 
                  command=self.fix_ai_mistakes).pack(side=tk.LEFT, padx=5)
        ttk.Button(manual_frame, text="🎭 Preview Mask", 
                  command=self.preview_mask).pack(side=tk.LEFT, padx=5)
        
        # Instructions
        instructions = (
            "Manual refinement helps when AI makes mistakes:\n\n"
            "1. 🖊️ Draw Subject Outline: Manually outline the subject you want to keep\n"
            "2. 🔧 Fix AI Mistakes: Paint over areas that were incorrectly removed\n"
            "3. 🎭 Preview Mask: See the transparency mask before final processing\n\n"
            "This is especially useful for complex subjects or unusual poses."
        )
        ttk.Label(manual_frame, text=instructions, justify=tk.LEFT, 
                 font=("Arial", 9), wraplength=400).pack(pady=10)
    
    def setup_image_display(self, parent):
        # Image display frame
        image_frame = ttk.Frame(parent)
        image_frame.pack(fill=tk.BOTH, expand=True, pady=10)
        
        # Original image
        self.original_frame = ttk.LabelFrame(image_frame, text="Original", padding="5")
        self.original_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        self.original_label = ttk.Label(self.original_frame, text="No image selected")
        self.original_label.pack(expand=True)
        
        # Processed image
        self.processed_frame = ttk.LabelFrame(image_frame, text="Background Removed", padding="5")
        self.processed_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5)
        self.processed_label = ttk.Label(self.processed_frame, text="Process an image")
        self.processed_label.pack(expand=True)
    
    def select_image(self):
        file_path = filedialog.askopenfilename(
            title="Select an image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff *.webp"), ("All files", "*.*")]
        )
        
        if file_path and self.bg_remover.is_supported_format(file_path):
            self.current_image = file_path
            self.display_image(file_path, self.original_label)
            self.basic_status_var.set(f"Selected: {Path(file_path).name}")
    
    def display_image(self, image_path, label, max_size=(350, 350)):
        try:
            image = Image.open(image_path)
            image.thumbnail(max_size, Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(image)
            label.configure(image=photo, text="")
            label.image = photo
        except Exception as e:
            label.configure(text=f"Error: {e}")
    
    def basic_remove_background(self):
        if not self.current_image:
            messagebox.showerror("Error", "Please select an image first!")
            return
        
        self._process_image(basic=True)
    
    def advanced_remove_background(self):
        if not self.current_image:
            messagebox.showerror("Error", "Please select an image first!")
            return
        
        self._process_image(basic=False)
    
    def _process_image(self, basic=True):
        def process():
            self.basic_status_var.set("Processing with advanced protection...")
            self.basic_progress.start()
            
            temp_output = Path(self.current_image).with_suffix('.png').with_name(
                Path(self.current_image).stem + "_advanced_bg_removed.png"
            )
            
            if basic:
                success, message = self.bg_remover.remove_background_with_protection(
                    self.current_image, str(temp_output), self.model_var.get(),
                    protect_center=False, multiple_passes=False, refine_edges=False
                )
            else:
                success, message = self.bg_remover.remove_background_with_protection(
                    self.current_image, str(temp_output), self.model_var.get(),
                    protect_center=self.protect_center_var.get(),
                    multiple_passes=self.multiple_passes_var.get(),
                    refine_edges=self.refine_edges_var.get()
                )
            
            self.basic_progress.stop()
            
            if success:
                self.processed_image = str(temp_output)
                self.display_image(str(temp_output), self.processed_label)
                self.basic_status_var.set("✅ " + message)
            else:
                messagebox.showerror("Error", message)
                self.basic_status_var.set("❌ Processing failed")
        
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
                messagebox.showinfo("Success", f"Saved: {file_path}")
                self.basic_status_var.set(f"💾 Saved: {Path(file_path).name}")
            except Exception as e:
                messagebox.showerror("Error", f"Save failed: {e}")
    
    def start_manual_selection(self):
        messagebox.showinfo("Manual Selection", 
                           "Manual selection feature coming soon!\n\n"
                           "For now, try the Advanced Protection options which "
                           "should significantly improve subject preservation.")
    
    def fix_ai_mistakes(self):
        messagebox.showinfo("Fix AI Mistakes", 
                           "AI mistake correction coming soon!\n\n"
                           "Try different models and advanced protection options first.")
    
    def preview_mask(self):
        messagebox.showinfo("Preview Mask", 
                           "Mask preview feature coming soon!\n\n"
                           "The current result shows the final image with transparency.")
    
    def is_supported_format(self, file_path):
        return Path(file_path).suffix.lower() in self.bg_remover.supported_formats

def main():
    if len(sys.argv) > 1 and sys.argv[1] == '--simple':
        # Simple CLI version
        print("Advanced Background Remover - CLI Mode")
        input_path = input("Enter input image path: ")
        output_path = input("Enter output path (or press Enter for auto): ")
        
        if not output_path:
            output_path = Path(input_path).with_suffix('.png').with_name(
                Path(input_path).stem + "_advanced_removed.png"
            )
        
        remover = AdvancedBackgroundRemover()
        success, message = remover.remove_background_with_protection(
            input_path, output_path, 
            protect_center=True, multiple_passes=True, refine_edges=True
        )
        print(f"Result: {message}")
    else:
        # GUI mode
        app = AdvancedBackgroundRemoverGUI()
        app.root.mainloop()

if __name__ == "__main__":
    main()
