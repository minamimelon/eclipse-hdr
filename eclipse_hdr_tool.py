import os
import rawpy
import cv2
import numpy as np
import argparse

class EclipseProcessor:
    def __init__(self, args):
        self.args = args
        self.output_dir = args.output
        if not os.path.isabs(self.output_dir):
            self.output_dir = os.path.join(args.input, "..", self.output_dir)
        
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

    def cv_imread(self, path):
        return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)

    def cv_imwrite(self, path, img):
        ext = os.path.splitext(path)[1]
        result, nparr = cv2.imencode(ext, img)
        if result:
            nparr.tofile(path)
            return True
        return False

    # ==========================================
    # Legacy Method: Threshold & Centroid
    # ==========================================
    def get_legacy_center(self, img_gray):
        blurred = cv2.GaussianBlur(img_gray, (9, 9), 0)
        _, thresh = cv2.threshold(blurred, 10, 255, cv2.THRESH_BINARY)
        M = cv2.moments(thresh)
        if M["m00"] != 0:
            return float(M["m10"] / M["m00"]), float(M["m01"] / M["m00"])
        return None

    def align_images_legacy(self, images):
        means = [np.mean(img) for img in images]
        ref_idx = np.argmax(means)
        ref_img = images[ref_idx]
        ref_gray = cv2.cvtColor(ref_img, cv2.COLOR_RGB2GRAY)
        
        ref_center = self.get_legacy_center(ref_gray)
        _, mask = cv2.threshold(cv2.GaussianBlur(ref_gray, (15, 15), 0), 5, 255, cv2.THRESH_BINARY)
        
        aligned = []
        h, w = ref_gray.shape
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-8)
        
        for i in range(len(images)):
            if i == ref_idx:
                aligned.append(images[i])
                continue
            
            curr_gray = cv2.cvtColor(images[i], cv2.COLOR_RGB2GRAY)
            curr_center = self.get_legacy_center(curr_gray)
            
            warp_matrix = np.eye(2, 3, dtype=np.float32)
            if ref_center is not None and curr_center is not None:
                warp_matrix[0, 2] = ref_center[0] - curr_center[0]
                warp_matrix[1, 2] = ref_center[1] - curr_center[1]
            
            try:
                (cc, warp_matrix) = cv2.findTransformECC(ref_gray, curr_gray, warp_matrix, 
                                                       cv2.MOTION_TRANSLATION, criteria, mask, 5)
                shifted = cv2.warpAffine(images[i], warp_matrix, (w, h), 
                                       flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP, 
                                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                aligned.append(shifted)
            except:
                M = np.float32([[1, 0, warp_matrix[0, 2]], [0, 1, warp_matrix[1, 2]]])
                shifted = cv2.warpAffine(images[i], M, (w, h), flags=cv2.INTER_LINEAR, 
                                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                aligned.append(shifted)
        return aligned

    # ==========================================
    # Advanced Method: Hough Circle / Full Disk
    # ==========================================
    def find_moon_disk_advanced(self, img_gray):
        h, w = img_gray.shape
        blurred = cv2.GaussianBlur(img_gray, (9, 9), 0)
        
        circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT, 1, h/2,
                                  param1=50, param2=30, minRadius=int(h*0.1), maxRadius=int(h*0.4))
        
        if circles is not None:
            circles = np.uint16(np.around(circles))
            c = circles[0, 0]
            return float(c[0]), float(c[1]), float(c[2])

        _, thresh = cv2.threshold(blurred, 5, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cnt = max(contours, key=cv2.contourArea)
            (x, y), r = cv2.minEnclosingCircle(cnt)
            if r > h*0.05:
                return float(x), float(y), float(r)
        return None

    def align_images_advanced(self, images):
        means = [np.mean(img) for img in images]
        ref_idx = np.argmax(means)
        ref_img = images[ref_idx]
        ref_gray = cv2.cvtColor(ref_img, cv2.COLOR_RGB2GRAY)
        
        ref_disk = self.find_moon_disk_advanced(ref_gray)
        if ref_disk is None:
            print("  Warning: Reference image moon disk not found, falling back to legacy alignment.")
            return self.align_images_legacy(images)

        ref_x, ref_y, ref_r = ref_disk
        
        mask = np.zeros_like(ref_gray)
        cv2.circle(mask, (int(ref_x), int(ref_y)), int(ref_r * 1.2), 255, -1)
        
        aligned = []
        h, w = ref_gray.shape
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 150, 1e-9)
        
        for i in range(len(images)):
            if i == ref_idx:
                aligned.append(images[i])
                continue
            
            curr_gray = cv2.cvtColor(images[i], cv2.COLOR_RGB2GRAY)
            curr_disk = self.find_moon_disk_advanced(curr_gray)
            
            warp_matrix = np.eye(2, 3, dtype=np.float32)
            if curr_disk:
                curr_x, curr_y, _ = curr_disk
                warp_matrix[0, 2] = ref_x - curr_x
                warp_matrix[1, 2] = ref_y - curr_y
            
            try:
                (cc, warp_matrix) = cv2.findTransformECC(ref_gray, curr_gray, warp_matrix, 
                                                       cv2.MOTION_TRANSLATION, criteria, mask, 5)
                shifted = cv2.warpAffine(images[i], warp_matrix, (w, h), 
                                       flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP, 
                                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                aligned.append(shifted)
            except:
                M = np.float32([[1, 0, warp_matrix[0, 2]], [0, 1, warp_matrix[1, 2]]])
                shifted = cv2.warpAffine(images[i], M, (w, h), flags=cv2.INTER_LINEAR, 
                                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
                aligned.append(shifted)
        return aligned

    def process_hdr_group(self, files, output_path):
        images = []
        for f in files:
            with rawpy.imread(f) as raw:
                rgb = raw.postprocess(use_camera_wb=True, no_auto_bright=True, bright=1.0, half_size=True)
                images.append(rgb)
        
        if self.args.method == 'legacy':
            images = self.align_images_legacy(images)
        else:
            images = self.align_images_advanced(images)
            
        merge_mertens = cv2.createMergeMertens(contrast_weight=1.0, saturation_weight=1.0, exposure_weight=1.0)
        res_mertens = merge_mertens.process(images)
        res_mertens_8bit = np.clip(res_mertens * 255, 0, 255).astype('uint8')
        res_bgr = cv2.cvtColor(res_mertens_8bit, cv2.COLOR_RGB2BGR)
        
        lab = cv2.cvtColor(res_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=self.args.clahe_limit, tileGridSize=(12,12))
        limg = cv2.merge((clahe.apply(l), a, b))
        return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

    def run(self):
        files = sorted([os.path.join(self.args.input, f) for f in os.listdir(self.args.input) 
                       if f.lower().endswith('.nef')])
        print(f"Found {len(files)} NEF files. Grouping by {self.args.bkt}. Method: {self.args.method}")
        
        hdr_frames = []
        for i in range(0, len(files), self.args.bkt):
            group = files[i:i+self.args.bkt]
            if len(group) < self.args.bkt: break
            
            out_name = f"frame_{os.path.basename(self.args.input)}_{i//self.args.bkt:04d}.jpg"
            out_path = os.path.join(self.output_dir, out_name)
            
            if os.path.exists(out_path):
                hdr_frames.append(out_path)
                continue
                
            print(f"Merging group {i//self.args.bkt:03d}...")
            try:
                hdr_img = self.process_hdr_group(group, out_path)
                self.cv_imwrite(out_path, hdr_img)
                hdr_frames.append(out_path)
            except Exception as e:
                print(f"Error processing group {i}: {e}")

        if not hdr_frames: return
        first_img = self.cv_imread(hdr_frames[0])
        h, w, _ = first_img.shape
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        
        parent_dir = os.path.dirname(self.args.input)
        folder_name = os.path.basename(self.args.input)

        if self.args.normal_video:
            out_v = os.path.join(parent_dir, f"{folder_name}_normal_{self.args.method}.mp4")
            writer = cv2.VideoWriter(out_v, fourcc, self.args.fps, (w, h))
            for f in hdr_frames: writer.write(self.cv_imread(f))
            writer.release()
            print(f"Normal video saved: {out_v}")

        if self.args.centered_video:
            out_v = os.path.join(parent_dir, f"{folder_name}_centered_{self.args.method}.mp4")
            writer = cv2.VideoWriter(out_v, fourcc, self.args.fps, (w, h))
            target_x, target_y = w/2, h/2
            
            for f in hdr_frames:
                img = self.cv_imread(f)
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                
                if self.args.method == 'legacy':
                    mc = self.get_legacy_center(gray)
                    if mc: mx, my = mc[0], mc[1]
                    else: mx, my = target_x, target_y
                else:
                    disk = self.find_moon_disk_advanced(gray)
                    if disk: mx, my = disk[0], disk[1]
                    else: mx, my = target_x, target_y
                    
                M = np.float32([[1, 0, target_x - mx], [0, 1, target_y - my]])
                img = cv2.warpAffine(img, M, (w, h))
                writer.write(img)
            writer.release()
            print(f"Centered video saved: {out_v}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Eclipse HDR Timelapse Tool")
    parser.add_argument("--input", required=True, help="Input directory containing NEF files")
    parser.add_argument("--output", default="hdr_cache", help="Cache directory for HDR frames")
    parser.add_argument("--bkt", type=int, default=5, help="Number of images per bracket")
    parser.add_argument("--fps", type=int, default=10, help="Video frame rate")
    parser.add_argument("--clahe-limit", type=float, default=4.0, help="CLAHE clip limit")
    parser.add_argument("--normal-video", action="store_true", help="Generate normal video")
    parser.add_argument("--centered-video", action="store_true", help="Generate centered video")
    parser.add_argument("--method", choices=['legacy', 'advanced'], default='advanced', 
                        help="Alignment method: 'legacy' (centroid) or 'advanced' (Hough circle disk)")
    
    EclipseProcessor(parser.parse_args()).run()
