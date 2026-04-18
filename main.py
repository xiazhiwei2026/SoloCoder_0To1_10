import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk, ImageFilter
import numpy as np

try:
    from PIL.Image import Resampling
    LANCZOS = Resampling.LANCZOS
except ImportError:
    LANCZOS = Image.LANCZOS


class MultiResolutionEnhancer:
    def __init__(self):
        pass

    def gaussian_blur(self, image, radius=2):
        return image.filter(ImageFilter.GaussianBlur(radius=radius))

    def subtract_images(self, img1, img2):
        arr1 = np.array(img1, dtype=np.float32)
        arr2 = np.array(img2, dtype=np.float32)
        result = arr1 - arr2
        return result

    def add_images(self, img1, img2):
        if isinstance(img1, Image.Image):
            arr1 = np.array(img1, dtype=np.float32)
        else:
            arr1 = np.array(img1, dtype=np.float32)
        
        if isinstance(img2, Image.Image):
            arr2 = np.array(img2, dtype=np.float32)
        else:
            arr2 = np.array(img2, dtype=np.float32)
        
        result = arr1 + arr2
        return result

    def downsample(self, image):
        width, height = image.size
        new_width = width // 2
        new_height = height // 2
        return image.resize((new_width, new_height), LANCZOS)

    def upsample(self, image, target_size=None):
        if isinstance(image, np.ndarray):
            is_float = image.dtype in [np.float32, np.float64]
            if is_float:
                min_val, max_val = image.min(), image.max()
                if max_val - min_val > 0:
                    normalized = ((image - min_val) / (max_val - min_val) * 255).astype(np.uint8)
                else:
                    normalized = np.zeros_like(image, dtype=np.uint8)
            else:
                normalized = image.astype(np.uint8)
            
            if len(normalized.shape) == 2:
                pil_img = Image.fromarray(normalized, mode='L')
            else:
                pil_img = Image.fromarray(normalized, mode='RGB' if normalized.shape[2] == 3 else 'RGBA')
        else:
            pil_img = image
        
        if target_size is None:
            width, height = pil_img.size
            target_size = (width * 2, height * 2)
        
        upsampled = pil_img.resize(target_size, LANCZOS)
        
        if isinstance(image, np.ndarray) and image.dtype in [np.float32, np.float64]:
            upsampled_arr = np.array(upsampled, dtype=np.float32)
            if max_val - min_val > 0:
                upsampled_arr = (upsampled_arr / 255.0) * (max_val - min_val) + min_val
            return upsampled_arr
        
        return upsampled

    def build_gaussian_pyramid(self, image, levels=None):
        pyramid = [image.copy()]
        current = image
        
        if levels is None:
            width, height = image.size
            levels = 0
            while width > 2 and height > 2:
                width = width // 2
                height = height // 2
                levels += 1
        
        for _ in range(levels):
            current = self.downsample(current)
            pyramid.append(current.copy())
        
        return pyramid

    def build_laplacian_pyramid(self, gaussian_pyramid, blur_radius=2):
        laplacian_pyramid = []
        
        for i in range(len(gaussian_pyramid) - 1):
            current = gaussian_pyramid[i]
            blurred = self.gaussian_blur(current, radius=blur_radius)
            laplacian = self.subtract_images(current, blurred)
            laplacian_pyramid.append(laplacian)
        
        laplacian_pyramid.append(gaussian_pyramid[-1])
        
        return laplacian_pyramid

    def reconstruct_from_laplacian(self, laplacian_pyramid, original_sizes, contrast_scale=1.0):
        reconstructed = laplacian_pyramid[-1]
        
        for i in range(len(laplacian_pyramid) - 2, -1, -1):
            target_size = original_sizes[i]
            upsampled = self.upsample(reconstructed, target_size)
            
            laplacian = laplacian_pyramid[i]
            if contrast_scale != 1.0:
                laplacian = laplacian * contrast_scale
            
            reconstructed = self.add_images(upsampled, laplacian)
        
        return reconstructed

    def normalize_image(self, image_array):
        if isinstance(image_array, Image.Image):
            return image_array
        
        arr = np.array(image_array, dtype=np.float32)
        
        if len(arr.shape) == 3 and arr.shape[2] == 4:
            rgb = arr[:, :, :3]
            alpha = arr[:, :, 3:4]
            
            min_val = rgb.min()
            max_val = rgb.max()
            
            if max_val - min_val > 0:
                rgb_normalized = ((rgb - min_val) / (max_val - min_val) * 255)
            else:
                rgb_normalized = rgb
            
            rgb_normalized = np.clip(rgb_normalized, 0, 255).astype(np.uint8)
            alpha_normalized = np.clip(alpha, 0, 255).astype(np.uint8)
            result = np.concatenate([rgb_normalized, alpha_normalized], axis=2)
        else:
            min_val = arr.min()
            max_val = arr.max()
            
            if max_val - min_val > 0:
                arr_normalized = ((arr - min_val) / (max_val - min_val) * 255)
            else:
                arr_normalized = arr
            
            arr_normalized = np.clip(arr_normalized, 0, 255).astype(np.uint8)
            result = arr_normalized
        
        if len(result.shape) == 2:
            return Image.fromarray(result, mode='L')
        elif result.shape[2] == 3:
            return Image.fromarray(result, mode='RGB')
        else:
            return Image.fromarray(result, mode='RGBA')

    def enhance_image(self, image, levels=None, blur_radius=2, contrast_scale=1.0):
        gaussian_pyramid = self.build_gaussian_pyramid(image, levels)
        
        original_sizes = [img.size for img in gaussian_pyramid]
        
        laplacian_pyramid = self.build_laplacian_pyramid(gaussian_pyramid, blur_radius)
        
        enhanced_array = self.reconstruct_from_laplacian(
            laplacian_pyramid, 
            original_sizes, 
            contrast_scale
        )
        
        enhanced_image = self.normalize_image(enhanced_array)
        
        return enhanced_image


class ImageEnhancerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("多分辨率重建图像对比度增强")
        self.root.geometry("1200x800")
        self.root.minsize(1000, 600)
        
        self.enhancer = MultiResolutionEnhancer()
        self.original_image = None
        self.enhanced_image = None
        
        self.setup_ui()
        
    def setup_ui(self):
        control_frame = ttk.Frame(self.root, padding="10")
        control_frame.pack(fill=tk.X, side=tk.TOP)
        
        ttk.Button(control_frame, text="载入图像", command=self.load_image).pack(side=tk.LEFT, padx=5)
        ttk.Button(control_frame, text="执行增强", command=self.enhance_image).pack(side=tk.LEFT, padx=5)
        ttk.Button(control_frame, text="保存结果", command=self.save_image).pack(side=tk.LEFT, padx=5)
        
        param_frame = ttk.LabelFrame(self.root, text="参数设置", padding="10")
        param_frame.pack(fill=tk.X, padx=10, pady=5)
        
        ttk.Label(param_frame, text="金字塔层数:").grid(row=0, column=0, sticky=tk.W, padx=5, pady=2)
        self.levels_var = tk.IntVar(value=0)
        self.levels_combo = ttk.Combobox(param_frame, textvariable=self.levels_var, 
                                           values=[0, 1, 2, 3, 4, 5, 6, 7, 8], width=10)
        self.levels_combo.grid(row=0, column=1, padx=5, pady=2)
        ttk.Label(param_frame, text="(0=自动)").grid(row=0, column=2, sticky=tk.W, padx=2)
        
        ttk.Label(param_frame, text="高斯模糊半径:").grid(row=0, column=3, sticky=tk.W, padx=5, pady=2)
        self.blur_var = tk.DoubleVar(value=2.0)
        self.blur_spin = ttk.Spinbox(param_frame, from_=0.5, to=10.0, increment=0.5, 
                                       textvariable=self.blur_var, width=10)
        self.blur_spin.grid(row=0, column=4, padx=5, pady=2)
        
        ttk.Label(param_frame, text="对比度增强系数:").grid(row=0, column=5, sticky=tk.W, padx=5, pady=2)
        self.contrast_var = tk.DoubleVar(value=1.5)
        self.contrast_spin = ttk.Spinbox(param_frame, from_=0.1, to=5.0, increment=0.1,
                                           textvariable=self.contrast_var, width=10)
        self.contrast_spin.grid(row=0, column=6, padx=5, pady=2)
        
        ttk.Button(param_frame, text="预览参数", command=self.preview_params).grid(row=0, column=7, padx=10, pady=2)
        
        image_frame = ttk.Frame(self.root, padding="10")
        image_frame.pack(fill=tk.BOTH, expand=True, side=tk.TOP)
        
        original_frame = ttk.LabelFrame(image_frame, text="原始图像", padding="5")
        original_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        
        self.original_canvas = tk.Canvas(original_frame, bg='lightgray', highlightthickness=1, 
                                          highlightbackground='gray')
        self.original_canvas.pack(fill=tk.BOTH, expand=True)
        
        enhanced_frame = ttk.LabelFrame(image_frame, text="增强后图像", padding="5")
        enhanced_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5)
        
        self.enhanced_canvas = tk.Canvas(enhanced_frame, bg='lightgray', highlightthickness=1,
                                           highlightbackground='gray')
        self.enhanced_canvas.pack(fill=tk.BOTH, expand=True)
        
        status_frame = ttk.Frame(self.root, padding="5")
        status_frame.pack(fill=tk.X, side=tk.BOTTOM)
        
        self.status_label = ttk.Label(status_frame, text="就绪 - 请载入图像开始处理")
        self.status_label.pack(side=tk.LEFT)
        
        self.info_label = ttk.Label(status_frame, text="")
        self.info_label.pack(side=tk.RIGHT)
        
        self.root.bind("<Configure>", self.on_resize)
        
    def load_image(self):
        file_path = filedialog.askopenfilename(
            title="选择图像文件",
            filetypes=[
                ("图像文件", "*.png *.jpg *.jpeg *.bmp *.gif *.tiff"),
                ("所有文件", "*.*")
            ]
        )
        
        if file_path:
            try:
                self.original_image = Image.open(file_path)
                if self.original_image.mode in ['P', 'PA']:
                    self.original_image = self.original_image.convert('RGBA')
                elif self.original_image.mode != 'RGB' and self.original_image.mode != 'RGBA':
                    self.original_image = self.original_image.convert('RGB')
                
                self.enhanced_image = None
                self.display_original_image()
                self.enhanced_canvas.delete("all")
                
                width, height = self.original_image.size
                self.info_label.config(text=f"图像尺寸: {width} x {height} | 模式: {self.original_image.mode}")
                self.status_label.config(text="图像已载入，请调整参数后执行增强")
                
            except Exception as e:
                messagebox.showerror("错误", f"无法载入图像: {str(e)}")
    
    def display_original_image(self):
        if self.original_image is None:
            return
        
        self.display_image(self.original_image, self.original_canvas, "original")
    
    def display_enhanced_image(self):
        if self.enhanced_image is None:
            return
        
        self.display_image(self.enhanced_image, self.enhanced_canvas, "enhanced")
    
    def display_image(self, image, canvas, cache_key):
        canvas_width = canvas.winfo_width()
        canvas_height = canvas.winfo_height()
        
        if canvas_width < 10 or canvas_height < 10:
            canvas.update_idletasks()
            canvas_width = canvas.winfo_width()
            canvas_height = canvas.winfo_height()
        
        img_width, img_height = image.size
        
        scale = min(canvas_width / img_width, canvas_height / img_height)
        if scale > 1.0:
            scale = 1.0
        
        new_width = int(img_width * scale)
        new_height = int(img_height * scale)
        
        if new_width < 1:
            new_width = 1
        if new_height < 1:
            new_height = 1
        
        try:
            display_image = image.resize((new_width, new_height), LANCZOS)
        except:
            display_image = image.resize((new_width, new_height), Image.ANTIALIAS)
        
        self.photo = ImageTk.PhotoImage(display_image)
        
        canvas.delete("all")
        
        x = (canvas_width - new_width) // 2
        y = (canvas_height - new_height) // 2
        
        canvas.create_image(x, y, anchor=tk.NW, image=self.photo)
        canvas.image = self.photo
    
    def enhance_image(self):
        if self.original_image is None:
            messagebox.showwarning("警告", "请先载入图像")
            return
        
        self.status_label.config(text="正在处理...")
        self.root.update_idletasks()
        
        try:
            levels = self.levels_var.get()
            if levels == 0:
                levels = None
            
            blur_radius = self.blur_var.get()
            contrast_scale = self.contrast_var.get()
            
            self.enhanced_image = self.enhancer.enhance_image(
                self.original_image,
                levels=levels,
                blur_radius=blur_radius,
                contrast_scale=contrast_scale
            )
            
            self.display_enhanced_image()
            self.status_label.config(text="处理完成！")
            
        except Exception as e:
            messagebox.showerror("错误", f"处理图像时出错: {str(e)}")
            self.status_label.config(text="处理失败")
    
    def preview_params(self):
        if self.original_image is None:
            messagebox.showwarning("警告", "请先载入图像")
            return
        
        width, height = self.original_image.size
        levels = self.levels_var.get()
        
        if levels == 0:
            temp_w, temp_h = width, height
            auto_levels = 0
            while temp_w > 2 and temp_h > 2:
                temp_w = temp_w // 2
                temp_h = temp_h // 2
                auto_levels += 1
            actual_levels = auto_levels
        else:
            actual_levels = levels
        
        pyramid_info = []
        current_w, current_h = width, height
        for i in range(actual_levels + 1):
            pyramid_info.append(f"第{i}层: {current_w} x {current_h}")
            current_w = current_w // 2
            current_h = current_h // 2
        
        info_text = (
            f"参数预览:\n\n"
            f"原始图像: {width} x {height}\n"
            f"金字塔层数: {actual_levels}\n"
            f"高斯模糊半径: {self.blur_var.get()}\n"
            f"对比度增强系数: {self.contrast_var.get()}\n\n"
            f"各层尺寸:\n" + "\n".join(pyramid_info)
        )
        
        messagebox.showinfo("参数预览", info_text)
    
    def save_image(self):
        if self.enhanced_image is None:
            messagebox.showwarning("警告", "没有可保存的图像，请先执行增强")
            return
        
        file_path = filedialog.asksaveasfilename(
            title="保存图像",
            defaultextension=".png",
            filetypes=[
                ("PNG图像", "*.png"),
                ("JPEG图像", "*.jpg *.jpeg"),
                ("BMP图像", "*.bmp"),
                ("TIFF图像", "*.tiff *.tif"),
                ("所有文件", "*.*")
            ]
        )
        
        if file_path:
            try:
                if file_path.lower().endswith(('.jpg', '.jpeg')) and self.enhanced_image.mode == 'RGBA':
                    save_image = self.enhanced_image.convert('RGB')
                else:
                    save_image = self.enhanced_image
                
                save_image.save(file_path)
                self.status_label.config(text=f"图像已保存到: {file_path}")
                messagebox.showinfo("成功", "图像保存成功！")
                
            except Exception as e:
                messagebox.showerror("错误", f"保存图像时出错: {str(e)}")
    
    def on_resize(self, event=None):
        if self.original_image is not None:
            self.display_original_image()
        if self.enhanced_image is not None:
            self.display_enhanced_image()


def main():
    root = tk.Tk()
    app = ImageEnhancerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
