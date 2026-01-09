import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt

class TextWatermarkEmbedding:
    """
    Text image watermarking implementation based on print-scan invariant
    and Fourier descriptor pixel flipping strategy.
    """
    
    def __init__(self, rho=300, delta=0.1):
        """
        Initialize with parameters from the paper:
        rho: quantization step size (ρ = 300)
        delta: pixel flipping range (δ = 0.1)
        """
        self.rho = rho
        self.delta = delta
    
    def get_t_value(self, x):
        """
        Get t value based on x range according to Equation (6)
        """
        if 0.4 <= x < 0.6:
            return 0.5
        elif 0.6 <= x < 0.8:
            return 0.7
        elif 0.8 <= x < 1.0:
            return 0.9
        elif 1.0 <= x < 1.2:
            return 1.1
        elif 1.2 <= x < 1.4:
            return 1.3
        elif 1.4 <= x < 1.6:
            return 1.5
        elif 1.6 <= x < 1.8:
            return 1.7
        elif 1.8 <= x < 2.0:
            return 1.9
        else:
            # For values outside range, use closest
            if x < 0.4:
                return 0.5
            else:
                return 1.9
    
    def quantization_function(self, x):
        """
        Equation (6) from the paper:
        f(x) = ((x - t) · ρ)²
        where t is determined by x's range, ρ = 300
        """
        t = self.get_t_value(x)
        return ((x - t) * self.rho) ** 2
    
    def solve_quantization_inverse(self, target_value, x_original):
        """
        Solve f(x_hat) = target_value for x_hat
        From f(x) = ((x - t) · ρ)²
        Solving: x = ±sqrt(target) / ρ + t
        
        We choose the solution closest to x_original
        """
        t = self.get_t_value(x_original)
        
        if target_value < 0:
            return x_original
        
        sqrt_target = np.sqrt(target_value)
        
        # Two possible solutions
        x_hat_1 = sqrt_target / self.rho + t
        x_hat_2 = -sqrt_target / self.rho + t
        
        # Choose solution closest to original value
        if abs(x_hat_1 - x_original) < abs(x_hat_2 - x_original):
            return x_hat_1
        else:
            return x_hat_2
    
    def convert_to_binary(self, image):
        """Convert input image to binary image"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
        return binary
    
    def denoise_and_filter(self, binary_image):
        """
        Denoise and remove characters whose pixels are less than threshold T
        T is greater than half of the average pixels of all characters
        """
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_image, connectivity=8)
        
        if num_labels > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            avg_pixels = np.mean(areas)
            T = avg_pixels / 2
        else:
            T = 0
        
        filtered = np.zeros_like(binary_image)
        valid_labels = []
        
        for label in range(1, num_labels):
            area = stats[label, cv2.CC_STAT_AREA]
            if area > T:
                filtered[labels == label] = 255
                valid_labels.append(label)
        
        return filtered, T, labels, stats, valid_labels
    
    def segment_characters(self, binary_image, labels, stats, valid_labels):
        """
        Segment characters into rows and columns
        """
        characters = {}
        black_pixels = {}
        
        char_info = []
        for label in valid_labels:
            x = stats[label, cv2.CC_STAT_LEFT]
            y = stats[label, cv2.CC_STAT_TOP]
            w = stats[label, cv2.CC_STAT_WIDTH]
            h = stats[label, cv2.CC_STAT_HEIGHT]
            
            char_mask = (labels == label).astype(np.uint8) * 255
            char_img = char_mask[y:y+h, x:x+w]
            
            char_info.append({
                'label': label,
                'x': x, 'y': y, 'w': w, 'h': h,
                'img': char_img,
                'pixels': np.sum(char_img == 255)
            })
        
        char_info.sort(key=lambda c: c['y'])
        
        rows = []
        if len(char_info) > 0:
            current_row = [char_info[0]]
            row_y = char_info[0]['y']
            row_h = char_info[0]['h']
            
            for char in char_info[1:]:
                if abs(char['y'] - row_y) < row_h * 0.5:
                    current_row.append(char)
                else:
                    rows.append(current_row)
                    current_row = [char]
                    row_y = char['y']
                    row_h = char['h']
            
            rows.append(current_row)
        
        for row in rows:
            row.sort(key=lambda c: c['x'])
        
        for i, row in enumerate(rows):
            for j, char in enumerate(row):
                characters[(i, j)] = char
                black_pixels[(i, j)] = char['pixels']
        
        return characters, black_pixels, rows
    
    def calculate_M_and_X(self, black_pixels, rows):
        """
        M = (1/N) * sum(b_1j)  -- Equation (9)
        X = {x_1, x_2, ..., x_s | x_s = b_s / M}  -- Equation (10)
        """
        first_row_pixels = [black_pixels[(0, j)] for j in range(len(rows[0]))]
        M = np.mean(first_row_pixels)
        
        X = []
        char_indices = []
        
        for i, row in enumerate(rows):
            if i == 0:
                continue
            for j in range(len(row)):
                x_s = black_pixels[(i, j)] / M
                X.append(x_s)
                char_indices.append((i, j))
        
        return M, X, char_indices
    
    def embed_watermark_bits(self, X, watermark):
        """
        Embed 2 bits per character according to quantization levels
        """
        X_hat = []
        L = len(watermark) // 2
        
        for l in range(min(L, len(X))):
            w_2l_minus_1 = watermark[2*l]
            w_2l = watermark[2*l + 1]
            
            # Determine target based on 2-bit pattern
            if w_2l_minus_1 == 0 and w_2l == 0:
                target = 900
            elif w_2l_minus_1 == 0 and w_2l == 1:
                target = 400
            elif w_2l_minus_1 == 1 and w_2l == 1:
                target = 100
            else:  # w_2l_minus_1 == 1 and w_2l == 0
                target = 0
            
            x_hat_l = self.solve_quantization_inverse(target, X[l])
            X_hat.append(x_hat_l)
        
        return X_hat
    
    def flip_character_pixels(self, char_info, f_s, M):
        """
        Pixel flipping using morphological operations (simplified from Fourier approach)
        """
        char_img = char_info['img'].copy()
        
        # If |f_s| <= 0.002, no change needed
        if abs(f_s) <= 0.002:
            return char_img
        
        # Calculate target pixel change
        target_pixel_change = int(f_s * M)
        
        if target_pixel_change == 0:
            return char_img
        
        # Apply erosion or dilation based on f_s sign
        kernel = np.ones((3, 3), np.uint8)
        iterations = abs(target_pixel_change) // 50 + 1
        
        if f_s < 0:
            # Need to remove pixels - erode
            modified = cv2.erode(char_img, kernel, iterations=min(iterations, 2))
        else:
            # Need to add pixels - dilate
            modified = cv2.dilate(char_img, kernel, iterations=min(iterations, 2))
        
        return modified
    
    def extract_watermark(self, watermarked_image_path):
        """
        Watermark extraction process according to Section 3.2
        """
        print(f"\n{'='*60}")
        print("WATERMARK EXTRACTION")
        print(f"{'='*60}")
        print(f"Loading watermarked image: {watermarked_image_path}")
        
        # Step 1: Convert to binary, denoise, filter
        image = cv2.imread(watermarked_image_path)
        if image is None:
            print(f"ERROR: Could not load image from {watermarked_image_path}")
            return None
        
        print("Converting to binary and filtering...")
        binary_image = self.convert_to_binary(image)
        filtered_image, T, labels, stats, valid_labels = self.denoise_and_filter(binary_image)
        
        # Step 2: Segment characters to get a' and b'
        print("Segmenting characters...")
        characters, black_pixels, rows = self.segment_characters(filtered_image, labels, stats, valid_labels)
        
        if len(rows) == 0:
            print("ERROR: No characters found")
            return None
        
        print(f"Found {len(rows)} rows with {sum(len(r) for r in rows)} characters")
        
        # Step 3: Calculate M_ps and X' according to Equations (11) and (12)
        print("Calculating M_ps and X'...")
        first_row_pixels = [black_pixels[(0, j)] for j in range(len(rows[0]))]
        M_ps = np.mean(first_row_pixels)  # Equation (11)
        print(f"M_ps (average pixels in first row): {M_ps:.2f}")
        
        X_prime = []
        char_indices = []
        
        for i, row in enumerate(rows):
            if i == 0:
                continue  # Skip first row
            for j in range(len(row)):
                x_prime_s = black_pixels[(i, j)] / M_ps  # Equation (12)
                X_prime.append(x_prime_s)
                char_indices.append((i, j))
        
        print(f"Number of characters with watermark: {len(X_prime)}")
        
        # Step 4: Extract watermark bits using quantization function
        print("Extracting watermark bits...")
        extracted_bits = []
        
        for s, x_prime_s in enumerate(X_prime):
            # Calculate f(x'_s) using Equation (6)
            f_x_prime = self.quantization_function(x_prime_s)
            
            # Decode watermark bits based on thresholds
            if 625 <= f_x_prime < 900:
                w_2s_minus_1, w_2s = 0, 0  # 2'b00
            elif 225 <= f_x_prime < 625:
                w_2s_minus_1, w_2s = 0, 1  # 2'b01
            elif 25 <= f_x_prime < 225:
                w_2s_minus_1, w_2s = 1, 1  # 2'b11
            elif 0 <= f_x_prime < 25:
                w_2s_minus_1, w_2s = 1, 0  # 2'b10
            else:
                # Out of range, skip or use closest
                if f_x_prime >= 900:
                    w_2s_minus_1, w_2s = 0, 0
                else:
                    w_2s_minus_1, w_2s = 1, 0
            
            extracted_bits.extend([w_2s_minus_1, w_2s])
            print(f"  Char {s+1}: x'={x_prime_s:.3f}, f(x')={f_x_prime:.2f} -> bits: {w_2s_minus_1}{w_2s}")
        
        print(f"\nExtracted watermark bits: {extracted_bits}")
        print(f"Total bits extracted: {len(extracted_bits)}")
        
        return extracted_bits
    
    def embed_watermark(self, image_path, watermark_bits, output_path='watermarked_output.png', show_comparison=True):
        """
        Main embedding function with visualization
        """
        print(f"Loading image: {image_path}")
        image = cv2.imread(image_path)
        if image is None:
            print(f"ERROR: Could not load image from {image_path}")
            return None
        
        original_display = image.copy()
        
        print("Converting to binary...")
        binary_image = self.convert_to_binary(image)
        
        print("Filtering characters...")
        filtered_image, T, labels, stats, valid_labels = self.denoise_and_filter(binary_image)
        
        print("Segmenting characters...")
        characters, black_pixels, rows = self.segment_characters(filtered_image, labels, stats, valid_labels)
        
        if len(rows) == 0:
            print("ERROR: No characters found")
            return None
        
        print(f"Found {len(rows)} rows with {sum(len(r) for r in rows)} characters")
        
        print("Calculating M and X...")
        M, X, char_indices = self.calculate_M_and_X(black_pixels, rows)
        print(f"M (average pixels in first row): {M:.2f}")
        print(f"Number of characters to watermark: {len(X)}")
        
        print(f"Embedding {len(watermark_bits)} watermark bits ({len(watermark_bits)//2} characters)...")
        X_hat = self.embed_watermark_bits(X, watermark_bits)
        
        F = [x_hat - x for x_hat, x in zip(X_hat, X[:len(X_hat)])]
        
        print("Flipping character pixels...")
        watermarked_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        watermarked_image = cv2.bitwise_not(self.convert_to_binary(image))
        
        for idx, (i, j) in enumerate(char_indices):
            char_info = characters[(i, j)]
            f_s = F[idx]
            
            modified_char = self.flip_character_pixels(char_info, f_s, M)
            
            y, x, h, w = char_info['y'], char_info['x'], char_info['h'], char_info['w']
            watermarked_image[y:y+h, x:x+w] = cv2.bitwise_not(modified_char)
            
            print(f"  Char {idx+1}: f_s={f_s:.4f}, X={X[idx]:.3f} -> X_hat={X_hat[idx]:.3f}")
        
        cv2.imwrite(output_path, watermarked_image)
        print(f"\nWatermarked image saved to: {output_path}")
        
        if show_comparison:
            fig, axes = plt.subplots(1, 2, figsize=(12, 6))
            axes[0].imshow(cv2.cvtColor(original_display, cv2.COLOR_BGR2RGB))
            axes[0].set_title('Original Image')
            axes[0].axis('off')
            
            axes[1].imshow(watermarked_image, cmap='gray')
            axes[1].set_title(f'Watermarked Image ({len(watermark_bits)} bits embedded)')
            axes[1].axis('off')
            
            plt.tight_layout()
            plt.savefig('comparison.png', dpi=150, bbox_inches='tight')
            print("Comparison saved to: comparison.png")
            plt.show()
        
        return watermarked_image

import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt

class TextWatermarkEmbedding:
    """
    Text image watermarking implementation based on print-scan invariant
    and Fourier descriptor pixel flipping strategy.
    """
    
    def __init__(self, rho=300, delta=0.1):
        """
        Initialize with parameters from the paper:
        rho: quantization step size (ρ = 300)
        delta: pixel flipping range (δ = 0.1)
        """
        self.rho = rho
        self.delta = delta
    
    def get_t_value(self, x):
        """
        Get t value based on x range according to Equation (6)
        """
        if 0.4 <= x < 0.6:
            return 0.5
        elif 0.6 <= x < 0.8:
            return 0.7
        elif 0.8 <= x < 1.0:
            return 0.9
        elif 1.0 <= x < 1.2:
            return 1.1
        elif 1.2 <= x < 1.4:
            return 1.3
        elif 1.4 <= x < 1.6:
            return 1.5
        elif 1.6 <= x < 1.8:
            return 1.7
        elif 1.8 <= x < 2.0:
            return 1.9
        else:
            # For values outside range, use closest
            if x < 0.4:
                return 0.5
            else:
                return 1.9
    
    def quantization_function(self, x):
        """
        Equation (6) from the paper:
        f(x) = ((x - t) · ρ)²
        where t is determined by x's range, ρ = 300
        """
        t = self.get_t_value(x)
        return ((x - t) * self.rho) ** 2
    
    def solve_quantization_inverse(self, target_value, x_original):
        """
        Solve f(x_hat) = target_value for x_hat
        From f(x) = ((x - t) · ρ)²
        Solving: x = ±sqrt(target) / ρ + t
        
        We choose the solution closest to x_original
        """
        t = self.get_t_value(x_original)
        
        if target_value < 0:
            return x_original
        
        sqrt_target = np.sqrt(target_value)
        
        # Two possible solutions
        x_hat_1 = sqrt_target / self.rho + t
        x_hat_2 = -sqrt_target / self.rho + t
        
        # Choose solution closest to original value
        if abs(x_hat_1 - x_original) < abs(x_hat_2 - x_original):
            return x_hat_1
        else:
            return x_hat_2
    
    def convert_to_binary(self, image):
        """Convert input image to binary image"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)
        return binary
    
    def denoise_and_filter(self, binary_image):
        """
        Denoise and remove characters whose pixels are less than threshold T
        T is greater than half of the average pixels of all characters
        """
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_image, connectivity=8)
        
        if num_labels > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            avg_pixels = np.mean(areas)
            T = avg_pixels / 2
        else:
            T = 0
        
        filtered = np.zeros_like(binary_image)
        valid_labels = []
        
        for label in range(1, num_labels):
            area = stats[label, cv2.CC_STAT_AREA]
            if area > T:
                filtered[labels == label] = 255
                valid_labels.append(label)
        
        return filtered, T, labels, stats, valid_labels
    
    def segment_characters(self, binary_image, labels, stats, valid_labels):
        """
        Segment characters into rows and columns
        """
        characters = {}
        black_pixels = {}
        
        char_info = []
        for label in valid_labels:
            x = stats[label, cv2.CC_STAT_LEFT]
            y = stats[label, cv2.CC_STAT_TOP]
            w = stats[label, cv2.CC_STAT_WIDTH]
            h = stats[label, cv2.CC_STAT_HEIGHT]
            
            char_mask = (labels == label).astype(np.uint8) * 255
            char_img = char_mask[y:y+h, x:x+w]
            
            char_info.append({
                'label': label,
                'x': x, 'y': y, 'w': w, 'h': h,
                'img': char_img,
                'pixels': np.sum(char_img == 255)
            })
        
        char_info.sort(key=lambda c: c['y'])
        
        rows = []
        if len(char_info) > 0:
            current_row = [char_info[0]]
            row_y = char_info[0]['y']
            row_h = char_info[0]['h']
            
            for char in char_info[1:]:
                if abs(char['y'] - row_y) < row_h * 0.5:
                    current_row.append(char)
                else:
                    rows.append(current_row)
                    current_row = [char]
                    row_y = char['y']
                    row_h = char['h']
            
            rows.append(current_row)
        
        for row in rows:
            row.sort(key=lambda c: c['x'])
        
        for i, row in enumerate(rows):
            for j, char in enumerate(row):
                characters[(i, j)] = char
                black_pixels[(i, j)] = char['pixels']
        
        return characters, black_pixels, rows
    
    def calculate_M_and_X(self, black_pixels, rows):
        """
        M = (1/N) * sum(b_1j)  -- Equation (9)
        X = {x_1, x_2, ..., x_s | x_s = b_s / M}  -- Equation (10)
        """
        first_row_pixels = [black_pixels[(0, j)] for j in range(len(rows[0]))]
        M = np.mean(first_row_pixels)
        
        X = []
        char_indices = []
        
        for i, row in enumerate(rows):
            if i == 0:
                continue
            for j in range(len(row)):
                x_s = black_pixels[(i, j)] / M
                X.append(x_s)
                char_indices.append((i, j))
        
        return M, X, char_indices
    
    def embed_watermark_bits(self, X, watermark):
        """
        Embed 2 bits per character according to quantization levels
        """
        X_hat = []
        L = len(watermark) // 2
        
        for l in range(len(X)):  # Embed for ALL characters
            w_2l_minus_1 = watermark[(2*l) % len(watermark)]
            w_2l = watermark[(2*l + 1) % len(watermark)]
            
            # Determine target based on 2-bit pattern
            if w_2l_minus_1 == 0 and w_2l == 0:
                target = 900
            elif w_2l_minus_1 == 0 and w_2l == 1:
                target = 400
            elif w_2l_minus_1 == 1 and w_2l == 1:
                target = 100
            else:  # w_2l_minus_1 == 1 and w_2l == 0
                target = 0
            
            x_hat_l = self.solve_quantization_inverse(target, X[l])
            X_hat.append(x_hat_l)
        
        return X_hat
    
    def flip_character_pixels(self, char_info, f_s, x_s, x_hat_s, M):
        """
        Pixel flipping strategy from Section 3.3 - EXACT implementation
        Uses Fourier descriptor to flip boundary pixels
        """
        char_img = char_info['img'].copy()
        
        # Step 2: If |f_s| <= 0.002, no change needed
        if abs(f_s) <= 0.002:
            return char_img
        
        # Step 3: Extract boundary and calculate Fourier descriptor
        contours, _ = cv2.findContours(char_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        
        if len(contours) == 0:
            return char_img
        
        # Get largest contour (main character boundary)
        boundary = max(contours, key=cv2.contourArea)
        boundary = boundary.squeeze()
        
        if len(boundary.shape) != 2 or boundary.shape[0] < 3:
            return char_img
        
        K_s = boundary.shape[0]  # Number of boundary points
        
        # Calculate Fourier descriptor F_s(u) according to Equation (4)
        z = boundary[:, 0] + 1j * boundary[:, 1]  # Complex representation
        F_s = np.fft.fft(z)  # Fourier descriptor
        
        # Initialize variables from Section 3.3
        P_s = K_s - 2
        beta_s_best = 10
        a_s_best = char_img.copy()
        T_s = max(K_s // 4, 10)  # Minimum threshold for P_s
        
        # Target in terms of actual pixel count
        x_hat_s_pixels = x_hat_s * M
        
        # Iterative flipping process
        max_iterations = K_s - T_s
        
        for iteration in range(max_iterations):
            # Step 4: Reconstruct boundary with Equation (5)
            F_s_modified = F_s.copy()
            
            # Keep only P_s components (high-frequency filtering)
            # Zero out middle frequencies, keep low and high
            if P_s < K_s:
                start_zero = P_s // 2
                end_zero = K_s - (P_s // 2)
                F_s_modified[start_zero:end_zero] = 0
            
            # Inverse FFT to reconstruct boundary
            z_reconstructed = np.fft.ifft(F_s_modified)
            boundary_reconstructed = np.column_stack([z_reconstructed.real, z_reconstructed.imag])
            boundary_reconstructed = boundary_reconstructed.astype(np.int32)
            
            # Fill the reconstructed boundary to get â_s
            a_hat_s = np.zeros_like(char_img)
            cv2.fillPoly(a_hat_s, [boundary_reconstructed], 255)
            
            # Step 5: Calculate a_s_new based on f_s sign
            if f_s < 0:
                # Intersection: remove pixels
                a_s_new = cv2.bitwise_and(char_img, a_hat_s)
            else:
                # Union: add pixels
                a_s_new = cv2.bitwise_or(char_img, a_hat_s)
            
            # Calculate print-scan invariant of a_s_new
            x_s_new_pixels = np.sum(a_s_new == 255)
            x_s_new = x_s_new_pixels / M
            
            # Get difference from target
            beta_s = abs(x_s_new - x_hat_s)
            
            # Step 6: Update best if improvement found
            if beta_s < beta_s_best:
                beta_s_best = beta_s
                a_s_best = a_s_new.copy()
            
            # Step 7: Check termination conditions
            if beta_s_best <= 0.002 or P_s < T_s:
                break
            
            # Otherwise, decrease P_s and continue
            P_s = P_s - 1
        
        return a_s_best
    
    
    def extract_watermark(self, watermarked_image_path):
        """
        Watermark extraction process according to Section 3.2
        """
        print(f"\n{'='*60}")
        print("WATERMARK EXTRACTION")
        print(f"{'='*60}")
        print(f"Loading watermarked image: {watermarked_image_path}")
        
        # Step 1: Convert to binary, denoise, filter
        image = cv2.imread(watermarked_image_path)
        if image is None:
            print(f"ERROR: Could not load image from {watermarked_image_path}")
            return None
        
        print("Converting to binary and filtering...")
        binary_image = self.convert_to_binary(image)
        filtered_image, T, labels, stats, valid_labels = self.denoise_and_filter(binary_image)
        
        # Step 2: Segment characters to get a' and b'
        print("Segmenting characters...")
        characters, black_pixels, rows = self.segment_characters(filtered_image, labels, stats, valid_labels)
        
        if len(rows) == 0:
            print("ERROR: No characters found")
            return None
        
        print(f"Found {len(rows)} rows with {sum(len(r) for r in rows)} characters")
        
        # Step 3: Calculate M_ps and X' according to Equations (11) and (12)
        print("Calculating M_ps and X'...")
        first_row_pixels = [black_pixels[(0, j)] for j in range(len(rows[0]))]
        M_ps = np.mean(first_row_pixels)  # Equation (11)
        print(f"M_ps (average pixels in first row): {M_ps:.2f}")
        
        X_prime = []
        char_indices = []
        
        for i, row in enumerate(rows):
            if i == 0:
                continue  # Skip first row
            for j in range(len(row)):
                x_prime_s = black_pixels[(i, j)] / M_ps  # Equation (12)
                X_prime.append(x_prime_s)
                char_indices.append((i, j))
        
        print(f"Number of characters with watermark: {len(X_prime)}")
        
        # Step 4: Extract watermark bits using quantization function
        print("Extracting watermark bits...")
        extracted_bits = []
        
        for s, x_prime_s in enumerate(X_prime):
            # Calculate f(x'_s) using Equation (6)
            f_x_prime = self.quantization_function(x_prime_s)
            
            # Decode watermark bits based on thresholds
            if 625 <= f_x_prime < 900:
                w_2s_minus_1, w_2s = 0, 0  # 2'b00
            elif 225 <= f_x_prime < 625:
                w_2s_minus_1, w_2s = 0, 1  # 2'b01
            elif 25 <= f_x_prime < 225:
                w_2s_minus_1, w_2s = 1, 1  # 2'b11
            elif 0 <= f_x_prime < 25:
                w_2s_minus_1, w_2s = 1, 0  # 2'b10
            else:
                # Out of range, skip or use closest
                if f_x_prime >= 900:
                    w_2s_minus_1, w_2s = 0, 0
                else:
                    w_2s_minus_1, w_2s = 1, 0
            
            extracted_bits.extend([w_2s_minus_1, w_2s])
            print(f"  Char {s+1}: x'={x_prime_s:.3f}, f(x')={f_x_prime:.2f} -> bits: {w_2s_minus_1}{w_2s}")
        
        print(f"\nExtracted watermark bits: {extracted_bits}")
        print(f"Total bits extracted: {len(extracted_bits)}")
        
        return extracted_bits
    
    def embed_watermark(self, image_path, watermark_bits, output_path='watermarked_output.png', show_comparison=True):
        """
        Main embedding function with visualization
        """
        print(f"Loading image: {image_path}")
        image = cv2.imread(image_path)
        if image is None:
            print(f"ERROR: Could not load image from {image_path}")
            return None
        
        original_display = image.copy()
        
        print("Converting to binary...")
        binary_image = self.convert_to_binary(image)
        
        print("Filtering characters...")
        filtered_image, T, labels, stats, valid_labels = self.denoise_and_filter(binary_image)
        
        print("Segmenting characters...")
        characters, black_pixels, rows = self.segment_characters(filtered_image, labels, stats, valid_labels)
        
        if len(rows) == 0:
            print("ERROR: No characters found")
            return None
        
        print(f"Found {len(rows)} rows with {sum(len(r) for r in rows)} characters")
        
        print("Calculating M and X...")
        M, X, char_indices = self.calculate_M_and_X(black_pixels, rows)
        print(f"M (average pixels in first row): {M:.2f}")
        print(f"Number of characters to watermark: {len(X)}")
        
        print(f"Embedding {len(watermark_bits)} watermark bits ({len(watermark_bits)//2} characters)...")
        X_hat = self.embed_watermark_bits(X, watermark_bits)
        
        F = [x_hat - x for x_hat, x in zip(X_hat, X[:len(X_hat)])]
        
        print("Flipping character pixels...")
        watermarked_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        watermarked_image = cv2.bitwise_not(self.convert_to_binary(image))
        
        for idx, (i, j) in enumerate(char_indices):
            char_info = characters[(i, j)]
            f_s = F[idx]
            
            modified_char = self.flip_character_pixels(char_info, f_s, X[idx], X_hat[idx], M)
            
            y, x, h, w = char_info['y'], char_info['x'], char_info['h'], char_info['w']
            watermarked_image[y:y+h, x:x+w] = cv2.bitwise_not(modified_char)
            
            print(f"  Char {idx+1}: f_s={f_s:.4f}, X={X[idx]:.3f} -> X_hat={X_hat[idx]:.3f}")
        
        cv2.imwrite(output_path, watermarked_image)
        print(f"\nWatermarked image saved to: {output_path}")
        
        if show_comparison:
            fig, axes = plt.subplots(1, 2, figsize=(12, 6))
            axes[0].imshow(cv2.cvtColor(original_display, cv2.COLOR_BGR2RGB))
            axes[0].set_title('Original Image')
            axes[0].axis('off')
            
            axes[1].imshow(watermarked_image, cmap='gray')
            axes[1].set_title(f'Watermarked Image ({len(watermark_bits)} bits embedded)')
            axes[1].axis('off')
            
            plt.tight_layout()
            plt.savefig('comparison.png', dpi=150, bbox_inches='tight')
            print("Comparison saved to: comparison.png")
            plt.show()
        
        return watermarked_image

if __name__ == "__main__":
    # Test with the uploaded image
    embedder = TextWatermarkEmbedding(rho=300, delta=0.1)
    
    # Watermark: "AB" in binary (example)
    # 2 bits per character = 4 bits total
    watermark_bits = [0, 0, 0, 1]  # 00, 01 = targets 900, 400
    
    print("="*60)
    print("TEXT IMAGE WATERMARK EMBEDDING")
    print("="*60)
    print(f"Original watermark bits: {watermark_bits}")
    print(f"Number of bits: {len(watermark_bits)}")
    print(f"Characters to be watermarked: {len(watermark_bits)//2}")
    print("="*60)
    
    # STEP 1: EMBEDDING
    result = embedder.embed_watermark(
        'output/contohteks.png',
        watermark_bits,
        output_path='watermarked_output.png',
        show_comparison=True
    )
    
    # STEP 2: EXTRACTION - ADD THIS PART!!!
    if result is not None:
        extracted_bits = embedder.extract_watermark('watermarked_output.png')
        
        # STEP 3: VERIFICATION
        print(f"\n{'='*60}")
        print("VERIFICATION")
        print(f"{'='*60}")
        print(f"Original bits:   {watermark_bits}")
        print(f"Extracted bits:  {extracted_bits}")
        
        if extracted_bits is not None:
            if extracted_bits[:len(watermark_bits)] == watermark_bits:
                print("✓ WATERMARK EXTRACTION SUCCESSFUL!")
            else:
                print("✗ Watermark mismatch")
        print(f"{'='*60}")
