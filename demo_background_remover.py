#!/usr/bin/env python3
"""
Demo script for the AI Background Remover

This script demonstrates different ways to use the background remover:
1. Single image processing
2. Batch processing
3. Different AI models

To use this demo, you'll need some test images in a 'test_images' folder.
"""

import os
from pathlib import Path
from background_remover import BackgroundRemover

def demo_single_image():
    """Demo processing a single image."""
    print("=== Single Image Processing Demo ===")
    
    # You would replace this with an actual image path
    test_image = "test_image.jpg"  # Replace with your image
    
    if not os.path.exists(test_image):
        print(f"Test image '{test_image}' not found.")
        print("To test single image processing:")
        print("1. Place an image file in the current directory")
        print("2. Update the 'test_image' variable with the filename")
        return
    
    bg_remover = BackgroundRemover()
    
    # Check if format is supported
    if not bg_remover.is_supported_format(test_image):
        print(f"Unsupported format: {test_image}")
        return
    
    output_path = f"{Path(test_image).stem}_no_background.png"
    
    print(f"Processing: {test_image}")
    print(f"Output: {output_path}")
    print("Using model: u2net")
    
    success, message = bg_remover.remove_background(test_image, output_path)
    
    if success:
        print(f"✅ {message}")
        print(f"Result saved as: {output_path}")
    else:
        print(f"❌ {message}")

def demo_batch_processing():
    """Demo batch processing multiple images."""
    print("\n=== Batch Processing Demo ===")
    
    input_folder = "test_images"  # Replace with your folder
    output_folder = "processed_images"
    
    if not os.path.exists(input_folder):
        print(f"Test folder '{input_folder}' not found.")
        print("To test batch processing:")
        print("1. Create a 'test_images' folder")
        print("2. Add some image files to it")
        print("3. Run this demo again")
        return
    
    bg_remover = BackgroundRemover()
    
    def progress_callback(current, total, filename):
        print(f"Processing {current}/{total}: {filename}")
    
    print(f"Input folder: {input_folder}")
    print(f"Output folder: {output_folder}")
    print("Using model: u2net")
    
    success, message = bg_remover.batch_process(
        input_folder, 
        output_folder, 
        progress_callback=progress_callback
    )
    
    if success:
        print(f"✅ {message}")
    else:
        print(f"❌ {message}")

def demo_different_models():
    """Demo using different AI models."""
    print("\n=== Different AI Models Demo ===")
    
    test_image = "test_image.jpg"  # Replace with your image
    
    if not os.path.exists(test_image):
        print(f"Test image '{test_image}' not found.")
        print("Skipping model comparison demo.")
        return
    
    bg_remover = BackgroundRemover()
    models = ["u2net", "u2net_human_seg", "u2netp", "silueta"]
    
    print(f"Testing different models on: {test_image}")
    
    for model in models:
        output_path = f"{Path(test_image).stem}_{model}_no_bg.png"
        print(f"\n🧠 Using model: {model}")
        print(f"   Output: {output_path}")
        
        success, message = bg_remover.remove_background(test_image, output_path, model)
        
        if success:
            print(f"   ✅ {message}")
        else:
            print(f"   ❌ {message}")

def show_usage_examples():
    """Show command-line usage examples."""
    print("\n=== Command Line Usage Examples ===")
    print()
    print("1. Launch GUI:")
    print("   python background_remover.py")
    print("   python background_remover.py --gui")
    print()
    print("2. Process single image:")
    print("   python background_remover.py -i input.jpg -o output.png")
    print("   python background_remover.py -i photo.jpg -o result.png -m u2net_human_seg")
    print()
    print("3. Batch process folder:")
    print("   python background_remover.py -b input_folder --batch-output output_folder")
    print("   python background_remover.py -b photos --batch-output results -m silueta")
    print()
    print("4. Available models:")
    for model in ["u2net", "u2net_human_seg", "u2netp", "silueta"]:
        print(f"   - {model}")
    print()

def main():
    print("🎨 AI Background Remover Demo")
    print("=" * 50)
    
    try:
        from rembg import remove
        print("✅ rembg library is available")
    except ImportError:
        print("❌ rembg library not installed!")
        print("Please install it using: pip install rembg")
        return
    
    show_usage_examples()
    
    # Run demos (uncomment the ones you want to test)
    # demo_single_image()
    # demo_batch_processing()
    # demo_different_models()
    
    print("\n🚀 To get started:")
    print("1. Run 'python background_remover.py' to launch the GUI")
    print("2. Or use command line options as shown above")
    print("3. Try the demo functions by uncommenting them in this script")

if __name__ == "__main__":
    main()
