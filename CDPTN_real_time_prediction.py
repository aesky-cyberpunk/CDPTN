import sys
import numpy as np
import torch
import torch.nn as nn
from PyQt5.QtWidgets import (QApplication, QMainWindow, QVBoxLayout, 
                            QWidget, QHBoxLayout, QCheckBox, QPushButton, QLabel)
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore
import serial
from queue import Queue
from PyQt5.QtCore import QThread, pyqtSignal
from datetime import datetime
import os
import time  
from scipy.ndimage import zoom  
import torch.nn as nn
import torch.nn.functional as F
import copy

class MorphologyAwareEncoder(nn.Module):
    def __init__(self, num_shapes=6, latent_dim=256, embed_dim=128):
        super().__init__()
        self.num_shapes = num_shapes
        self.latent_dim = latent_dim
        
        self.shape_embedding = nn.Embedding(num_shapes, embed_dim)
        
        self.feature_extractor = nn.Sequential(
            nn.Linear(embed_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            
            nn.Linear(512, 512),
            nn.LayerNorm(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )
        
        self.fc_mu = nn.Linear(512, latent_dim)
        self.fc_logvar = nn.Linear(512, latent_dim)
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0, std=0.02)
    
    def reparameterize(self, mu, logvar):
        """Reparameterization trick: z = μ + σ * ε"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z
    
    def forward(self, shape_idx, return_distribution=False):
        if shape_idx.dim() > 1:
            shape_idx = shape_idx.squeeze(-1)
        
        x = self.shape_embedding(shape_idx)
        x = self.feature_extractor(x)
        
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        z = self.reparameterize(mu, logvar)
        
        if return_distribution:
            return z, mu, logvar
        else:
            return z
    
    def interpolate(self, shape_idx_a, shape_idx_b, alpha=0.5):
        """Morphology interpolation between two shapes"""
        with torch.no_grad():
            x_a = self.shape_embedding(shape_idx_a)
            x_a = self.feature_extractor(x_a)
            mu_a = self.fc_mu(x_a)
            
            x_b = self.shape_embedding(shape_idx_b)
            x_b = self.feature_extractor(x_b)
            mu_b = self.fc_mu(x_b)
            
            z_interp = (1 - alpha) * mu_a + alpha * mu_b
        
        return z_interp


class CDPTN(nn.Module):
    """Cross-domain physics model with VAE-based morphology encoder"""
    def __init__(
        self,
        num_shapes=6,
        sim_shape=(64, 64),
        real_shape=(10, 10),
        shape_latent_dim=256,
        base_channels=32
    ):
        super().__init__()
        
        self.num_shapes = num_shapes
        self.sim_shape = sim_shape
        self.real_shape = real_shape
        self.shape_latent_dim = shape_latent_dim
        
        # Morphology encoder
        self.morphology_encoder = MorphologyAwareEncoder(
            num_shapes=num_shapes,
            latent_dim=shape_latent_dim,
            embed_dim=128
        )
        
        # SIM encoder
        self.sim_encoder = nn.Sequential(
            nn.Conv2d(1, base_channels, kernel_size=7, padding=3),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(base_channels, base_channels*2, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(base_channels*2),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(base_channels*2, base_channels*4, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(base_channels*4),
            nn.ReLU(inplace=True),
        )
        
        # REAL encoder
        self.real_encoder = nn.Sequential(
            nn.Conv2d(1, base_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(base_channels, base_channels*2, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels*2),
            nn.ReLU(inplace=True),
        )
        
        # Shape modulators
        sim_enc_h, sim_enc_w = sim_shape[0] // 4, sim_shape[1] // 4
        
        self.sim_shape_modulator = nn.Sequential(
            nn.Linear(shape_latent_dim, base_channels * 4 * sim_enc_h * sim_enc_w),
            nn.ReLU(inplace=True)
        )
        
        self.real_shape_modulator = nn.Sequential(
            nn.Linear(shape_latent_dim, base_channels * 2 * real_shape[0] * real_shape[1]),
            nn.ReLU(inplace=True)
        )
        
        # SIM to REAL decoder
        self.sim_to_real_decoder = nn.Sequential(
            nn.Conv2d(base_channels*4, base_channels*2, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels*2),
            nn.ReLU(inplace=True),
            
            nn.AdaptiveAvgPool2d(real_shape),
            
            nn.Conv2d(base_channels*2, base_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(base_channels, 1, kernel_size=3, padding=1),
            nn.Sigmoid()
        )
        
        # REAL to SIM decoder (10×10 → 64×64)
        self.real_to_sim_decoder = nn.Sequential(
            nn.ConvTranspose2d(base_channels*2, base_channels*4, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(base_channels*4),
            nn.ReLU(inplace=True),
            
            nn.ConvTranspose2d(base_channels*4, base_channels*2, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(base_channels*2),
            nn.ReLU(inplace=True),
            
            nn.ConvTranspose2d(base_channels*2, base_channels, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            
            # Refinement
            nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(base_channels, 1, kernel_size=3, padding=1),
            nn.Sigmoid()
        )
    
    def forward(self, x, source_domain, target_domain, shape_idx, return_kl=False):
        if len(x.shape) == 5:
            x = x.squeeze(1)
        
        B, T, H, W = x.shape
        
        # Encode morphology features
        if return_kl:
            shape_features, mu, logvar = self.morphology_encoder(shape_idx, return_distribution=True)
            kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1).mean()
        else:
            shape_features = self.morphology_encoder(shape_idx)
            kl_loss = None
        
        # Process each frame
        outputs = []
        
        for t in range(T):
            frame = x[:, t:t+1, :, :]
            
            if source_domain == 'sim':
                domain_features = self.sim_encoder(frame)
                
                B, C, H_f, W_f = domain_features.shape
                shape_mod = self.sim_shape_modulator(shape_features)
                shape_mod = shape_mod.view(B, C, H_f, W_f)
                combined_features = domain_features * shape_mod
                
                if target_domain == 'real':
                    output_frame = self.sim_to_real_decoder(combined_features)
                else:
                    raise ValueError("SIM to SIM not supported")
            
            elif source_domain == 'real':
                domain_features = self.real_encoder(frame)  # [B, C, H, W]
                
                # Fuse morphological features
                B, C, H_f, W_f = domain_features.shape
                shape_mod = self.real_shape_modulator(shape_features)
                shape_mod = shape_mod.view(B, C, H_f, W_f)
                combined_features = domain_features * shape_mod
                
                # Decode to target domain
                if target_domain == 'sim':
                    output_frame = self.real_to_sim_decoder(combined_features)
                    # Ensure output size is exactly 64×64 (decoder might output 80×80)
                    if output_frame.shape[-2:] != (64, 64):
                        output_frame = F.interpolate(output_frame, size=(64, 64), mode='bilinear', align_corners=False)
                else:
                    raise ValueError("REAL to REAL not supported")
            
            outputs.append(output_frame)
        
        output = torch.cat(outputs, dim=1)
        
        if return_kl:
            return output, kl_loss
        else:
            return output


class SensorReader(QThread):
    """Sensor data reading thread"""
    data_ready = pyqtSignal(np.ndarray)
    fps_signal = pyqtSignal(int)
    
    def __init__(self, port='COM4', baudrate=460800):
        super().__init__()
        self.port = port
        self.baudrate = baudrate
        self.ser = None
        self.running = False
        self.buffer = bytearray()
        self.FRAME_HEADER = b'\x55\xAA\xBB\xCC'
        self.FRAME_TAIL = b'\xAA\x55\x66\x77'
        
        self.zero_offset = None
        self.correction = None
        self.apply_calibration = True
        self.apply_zero_offset = True
        
        # Calibration parameters
        self.calibration_frames = 30
        self.calibration_mode = True
        self.calibration_data = []
        
        print(f"[SensorReader] Initializing sensor reader - Port: {self.port}")
        
    def load_calibration_files(self):
        base_path = os.path.dirname(os.path.abspath(__file__))
        
        corr_path = os.path.join(base_path, 'correction_coeffs.csv')
        if os.path.exists(corr_path):
            try:
                import pandas as pd
                corr_df = pd.read_csv(corr_path)
                self.correction = corr_df.values.flatten()
                print(f"✓ Correction coefficients loaded")
            except Exception as e:
                print(f"✗ Failed to load correction coefficients: {e}")
        
        zero_path = os.path.join(base_path, 'zero_point_offset.csv')
        if os.path.exists(zero_path):
            try:
                import pandas as pd
                zero_df = pd.read_csv(zero_path)
                self.zero_offset = zero_df.values.flatten().astype(np.float32)
                self.calibration_mode = False
                print(f"✓ Zero-point offset loaded, skipping real-time calibration")
            except Exception as e:
                print(f"✗ Failed to load zero-point offset: {e}")
                print("  Will use real-time calibration")
    
    def run(self):
        try:
            print(f"[SensorReader] Connecting to serial port...")
            self.ser = serial.Serial(self.port, self.baudrate, timeout=1)
            print(f"[SensorReader] Serial port connected")
            
            self.load_calibration_files()
            self.running = True
            self.frame_counter = 0
            self.last_fps_time = datetime.now()
            
            while self.running:
                if self.ser and self.ser.is_open and self.ser.in_waiting > 0:
                    data = self.ser.read(self.ser.in_waiting)
                    self.buffer.extend(data)
                    
                    start_index = self.buffer.find(self.FRAME_HEADER)
                    while start_index != -1:
                        end_index = self.buffer.find(self.FRAME_TAIL, start_index + len(self.FRAME_HEADER))
                        if end_index != -1:
                            frame = self.buffer[start_index:end_index + len(self.FRAME_TAIL)]
                            payload = frame[len(self.FRAME_HEADER):-len(self.FRAME_TAIL)]
                            parsed = np.frombuffer(payload, dtype=np.uint16)
                            
                            if len(parsed) == 1000:
                                self.frame_counter += 1
                                now = datetime.now()
                                if (now - self.last_fps_time).total_seconds() >= 1.0:
                                    self.fps_signal.emit(self.frame_counter)
                                    self.frame_counter = 0
                                    self.last_fps_time = now
                                
                                frames = np.array(parsed, dtype=np.float32).reshape(10, 100)
                                
                                if self.calibration_mode:
                                    calibration_sample = frames.mean(axis=0)
                                    self.calibration_data.append(calibration_sample)
                                    print(f"[SensorReader] Zero-point calibration... {len(self.calibration_data)}/{self.calibration_frames}")
                                    
                                    if len(self.calibration_data) >= self.calibration_frames:
                                        self.zero_offset = np.mean(self.calibration_data, axis=0).astype(np.float32)
                                        self.calibration_mode = False
                                        print(f"[SensorReader] Zero-point calibration completed!")
                                    else:
                                        continue
                                
                                if self.zero_offset is not None and not self.calibration_mode:
                                    if self.apply_zero_offset:
                                        frames = frames - self.zero_offset
                                    
                                    if self.correction is not None and self.apply_calibration:
                                        for i in range(10):
                                            frames[i] = frames[i] * self.correction
                                    
                                    avg_frame = frames.mean(axis=0).reshape(10, 10)
                                    avg_frame = np.clip(avg_frame, 0, 2700) / 2700.0
                                    self.data_ready.emit(avg_frame)
                            
                            self.buffer = self.buffer[end_index + len(self.FRAME_TAIL):]
                            start_index = self.buffer.find(self.FRAME_HEADER)
                        else:
                            break
                            
        except Exception as e:
            print(f"[SensorReader] Exception: {e}")
            import traceback
            traceback.print_exc()
        finally:
            if self.ser and self.ser.is_open:
                self.ser.close()
                print('[SensorReader] Serial port closed')
    
    def stop(self):
        self.running = False
        if self.ser and self.ser.is_open:
            self.ser.close()


# ============================================================================
# Main Visualization Window
# ============================================================================

class RealTimeSimPredictor(QMainWindow):
    """Real-time super-resolution visualization"""
    
    def __init__(self, model_path=None, device='cuda'):
        super().__init__()
        self.setWindowTitle("Real-time Super-Resolution (CDPTN)")
        self.device = device if torch.cuda.is_available() else 'cpu'
        
        self.shape_names = ['byz', 'jyt', 'salz', 'silz', 'tuoyuan', 'yt']
        self.current_shape_idx = 0
        
        self.prediction_threshold = 0.05
        self.contact_threshold = 0.02
        
        self.model = self.load_model(model_path)
        
        self.latest_data = None
        self.data_lock = False
        
        self.pred_sim_smoothed = None
        self.smooth_alpha = 0.3
        
        self.init_ui()
        
        self.sensor_reader = SensorReader()
        self.sensor_reader.data_ready.connect(self.receive_data)
        self.sensor_reader.fps_signal.connect(self.update_fps)
        self.sensor_reader.start()
        
        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.update_display)
        self.timer.start(100)
        
        self.fps = 0
        self.skip_counter = 0
        
        self.last_predict_time = 0
        self.predict_times = []
        
    def load_model(self, model_path, num_shapes=6):
        print(f"[Model] Initializing model (num_shapes={num_shapes})...")
        model = CDPTN(
            num_shapes=num_shapes,
            sim_shape=(64, 64),
            real_shape=(10, 10),
            shape_latent_dim=256,
            base_channels=32
        ).to(self.device)
        
        if model_path and os.path.exists(model_path):
            print(f"[Model] Loading weights: {model_path}")
            try:
                checkpoint = torch.load(model_path, map_location=self.device)
                if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                    model.load_state_dict(checkpoint['model_state_dict'])
                    print(f"[Model] ✓ Model loaded successfully")
                    if 'epoch' in checkpoint:
                        print(f"[Model]   Training epoch: {checkpoint['epoch']}")
                    if 'val_loss' in checkpoint:
                        print(f"[Model]   Validation loss: {checkpoint['val_loss']:.4f}")
                else:
                    model.load_state_dict(checkpoint)
                    print(f"[Model] ✓ Model loaded successfully")
            except Exception as e:
                print(f"[Model] ✗ Model loading failed: {e}")
                print(f"[Model] ⚠ Will use untrained model")
        else:
            if model_path:
                print(f"[Model] ✗ Model file not found: {model_path}")
            print(f"[Model] ⚠ Using untrained model (output will be random)")
        
        model.eval()
        
        # If using GPU, try to use half precision acceleration
        if self.device == 'cuda':
            try:
                model = model.half()
                print(f"[Model] ✓ FP16 half precision enabled")
            except:
                print(f"[Model] ⚠ FP16 acceleration failed, using FP32")
        
        return model
    
    def init_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        
        v_layout = QVBoxLayout(main_widget)
        
        self.graphics_widget = pg.GraphicsLayoutWidget()
        v_layout.addWidget(self.graphics_widget)
        
        button_layout = QHBoxLayout()
        v_layout.addLayout(button_layout)
        
        self.fps_label = QLabel("FPS: 0")
        button_layout.addWidget(self.fps_label)
        
        from PyQt5.QtWidgets import QComboBox
        
        button_layout.addStretch()
        
        shape_label = QLabel("Shape:")
        button_layout.addWidget(shape_label)
        
        self.shape_combo = QComboBox()
        self.shape_combo.addItems(self.shape_names)
        self.shape_combo.currentIndexChanged.connect(self.on_shape_changed)
        button_layout.addWidget(self.shape_combo)
        
        self.shape_idx_label = QLabel(f"ID: {self.current_shape_idx}")
        button_layout.addWidget(self.shape_idx_label)
        
        button_layout.addStretch()
        from PyQt5.QtWidgets import QSlider
        from PyQt5.QtCore import Qt
        
        smooth_label = QLabel("Smooth:")
        button_layout.addWidget(smooth_label)
        
        self.smooth_slider = QSlider(Qt.Horizontal)
        self.smooth_slider.setMinimum(0)
        self.smooth_slider.setMaximum(90)
        self.smooth_slider.setValue(int(self.smooth_alpha * 100))
        self.smooth_slider.setMaximumWidth(100)
        self.smooth_slider.valueChanged.connect(self.on_smooth_changed)
        button_layout.addWidget(self.smooth_slider)
        
        self.smooth_label = QLabel(f"{self.smooth_alpha:.2f}")
        button_layout.addWidget(self.smooth_label)
        
        button_layout.addStretch()
        
        threshold_label = QLabel("Threshold:")
        button_layout.addWidget(threshold_label)
        
        self.threshold_slider = QSlider(Qt.Horizontal)
        self.threshold_slider.setMinimum(1)
        self.threshold_slider.setMaximum(20)
        self.threshold_slider.setValue(int(self.prediction_threshold * 100))
        self.threshold_slider.setMaximumWidth(100)
        self.threshold_slider.valueChanged.connect(self.on_threshold_changed)
        button_layout.addWidget(self.threshold_slider)
        
        self.threshold_label = QLabel(f"{self.prediction_threshold:.2f}")
        button_layout.addWidget(self.threshold_label)
        
        button_layout.addStretch()
        self.stats_label = QLabel("Prediction: --")
        button_layout.addWidget(self.stats_label)
        
        self.plot_real = self.graphics_widget.addPlot(title="Real Input (Sensor 10×10)", row=0, col=0)
        self.image_real = pg.ImageItem()
        self.plot_real.addItem(self.image_real)
        self.plot_real.setLabels(left='Y', bottom='X')
        
        self.plot_interp = self.graphics_widget.addPlot(title="Simple Interpolation (Baseline 64×64)", row=0, col=1)
        self.image_interp = pg.ImageItem()
        self.plot_interp.addItem(self.image_interp)
        self.plot_interp.setLabels(left='Y', bottom='X')
        
        self.plot_sim = self.graphics_widget.addPlot(title="Our Method (Prediction 64×64)", row=0, col=2)
        self.image_sim = pg.ImageItem()
        self.plot_sim.addItem(self.image_sim)
        self.plot_sim.setLabels(left='Y', bottom='X')
        
        try:
            cmap_real = pg.colormap.get('gray', source='matplotlib')
            cmap_interp = pg.colormap.get('Reds', source='matplotlib')
            cmap_sim = pg.colormap.get('Blues', source='matplotlib')
            
            if cmap_real:
                self.image_real.setColorMap(cmap_real)
            if cmap_interp:
                self.image_interp.setColorMap(cmap_interp)
            if cmap_sim:
                self.image_sim.setColorMap(cmap_sim)
        except:
            print("[UI] Using default color mapping")
        
        try:
            colorbar_real = pg.ColorBarItem(values=(0, 1), colorMap=cmap_real)
            colorbar_real.setImageItem(self.image_real)
            
            colorbar_interp = pg.ColorBarItem(values=(0, 1), colorMap=cmap_interp)
            colorbar_interp.setImageItem(self.image_interp)
            
            colorbar_sim = pg.ColorBarItem(values=(0, 1), colorMap=cmap_sim)
            colorbar_sim.setImageItem(self.image_sim)
        except:
            print("[UI] ColorBar creation failed")
    
    def on_shape_changed(self, index):
        self.current_shape_idx = index
        self.shape_idx_label.setText(f"ID: {self.current_shape_idx}")
        shape_name = self.shape_names[index]
        print(f"[UI] Morphology: {shape_name} (ID: {index})")
        self.pred_sim_smoothed = None
    
    def on_smooth_changed(self, value):
        self.smooth_alpha = value / 100.0
        self.smooth_label.setText(f"{self.smooth_alpha:.2f}")
    
    def on_threshold_changed(self, value):
        self.prediction_threshold = value / 100.0
        self.threshold_label.setText(f"{self.prediction_threshold:.2f}")
    
    def receive_data(self, real_data_10x10):
        if not self.data_lock:
            self.latest_data = real_data_10x10
    
    def update_display(self):
        if self.latest_data is None:
            return
        
        self.data_lock = True
        real_data = self.latest_data.copy()
        self.data_lock = False
        
        try:
            self.image_real.setImage(real_data, levels=(0, 1))
            
            # Simple interpolation comparison - use bicubic interpolation to upscale 10×10 to 64×64
            from scipy.ndimage import zoom

            interp_data = zoom(real_data, zoom=6.4, order=3)
            interp_data = np.clip(interp_data, 0, 1)
            self.image_interp.setImage(interp_data, levels=(0, 1))
            

            # Contact detection - avoid meaningless predictions
            data_max = real_data.max()
            if data_max < self.prediction_threshold:
                if self.pred_sim_smoothed is not None:
                    self.pred_sim_smoothed *= 0.8
                    self.image_sim.setImage(self.pred_sim_smoothed, levels=(0, 1))
                else:
                    self.image_sim.setImage(np.zeros((64, 64)), levels=(0, 1))
                
                self.stats_label.setText(f"No Contact (max={data_max:.3f} < {self.prediction_threshold:.3f})")
                return
            
            # Check 2: Are there enough contact points
            contact_points = np.sum(real_data > self.contact_threshold)
            contact_ratio = contact_points / real_data.size
            if contact_ratio < 0.05:  # At least 5% of points have contact
                if self.pred_sim_smoothed is not None:
                    self.pred_sim_smoothed *= 0.8
                    self.image_sim.setImage(self.pred_sim_smoothed, levels=(0, 1))
                else:
                    self.image_sim.setImage(np.zeros((64, 64)), levels=(0, 1))
                
                self.stats_label.setText(f"Insufficient Contact ({contact_points} pts, {contact_ratio*100:.1f}%)")
                return

            self.skip_counter += 1
            if self.skip_counter % 2 != 0:
                return

            start_time = time.time()
            
            # Model prediction
            with torch.no_grad():
                real_10frames = np.tile(real_data[np.newaxis, :, :], (10, 1, 1))  # [10, 10, 10]
                
                real_tensor = torch.from_numpy(real_10frames).float().unsqueeze(0).to(self.device)
                
                if self.device == 'cuda' and next(self.model.parameters()).dtype == torch.float16:
                    real_tensor = real_tensor.half()
                
                real_min = real_tensor.min()
                real_max = real_tensor.max()
                if real_max > real_min:
                    real_tensor = (real_tensor - real_min) / (real_max - real_min + 1e-8)
                
                shape_idx = torch.tensor([self.current_shape_idx]).to(self.device)
                pred_sim = self.model(real_tensor, 'real', 'sim', shape_idx)
                pred_sim_frame = pred_sim[0, 0].cpu().numpy() 
                

                if self.pred_sim_smoothed is None:
                    self.pred_sim_smoothed = pred_sim_frame.copy()
                else:
                    self.pred_sim_smoothed = (
                        self.smooth_alpha * pred_sim_frame + 
                        (1 - self.smooth_alpha) * self.pred_sim_smoothed
                    )
                
                pred_sim_frame = self.pred_sim_smoothed
                pred_mean = pred_sim_frame.mean()
                pred_max = pred_sim_frame.max()
                pred_min = pred_sim_frame.min()

                # Update statistics label
                self.stats_label.setText(
                    f"min={pred_min:.3f}, max={pred_max:.3f}, mean={pred_mean:.3f}"
                )

                if pred_max > pred_min:
                    pred_sim_display = (pred_sim_frame - pred_min) / (pred_max - pred_min + 1e-8)
                else:
                    pred_sim_display = pred_sim_frame
                
                pred_sim_display = np.clip(pred_sim_display, 0, 1)

                self.image_sim.setImage(pred_sim_display, levels=(0, 1))
                predict_time = (time.time() - start_time) * 1000
                self.predict_times.append(predict_time)
                if len(self.predict_times) > 10:
                    self.predict_times.pop(0)
                avg_time = np.mean(self.predict_times)
                if self.skip_counter % 20 == 0:
                    print(f"[Perf] average prediction time: {avg_time:.1f}ms, FPS: {1000/avg_time:.1f}")
                
        except Exception as e:
            print(f"[Display] display error: {e}")
            import traceback
            traceback.print_exc()
    
    def update_fps(self, fps):
        self.fps = fps
        self.fps_label.setText(f"FPS: {fps}")
    
    def closeEvent(self, event):
        self.timer.stop()
        self.sensor_reader.stop()
        self.sensor_reader.wait(3000)
        if self.sensor_reader.isRunning():
            self.sensor_reader.terminate()
        event.accept()


# ============================================================================
# Main Program
# ============================================================================

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Real-time super-resolution prediction')
    parser.add_argument('--model', type=str, default='CDPTN_model_real10_sim64.pth', 
                       help='Path to the trained model weights')
    parser.add_argument('--device', type=str, default='cuda', 
                       help='Device: cuda or cpu')
    parser.add_argument('--port', type=str, default='COM8', 
                       help='Serial port number')
    
    args = parser.parse_args()

    app = QApplication(sys.argv)
    
    # Create main window
    main_window = RealTimeSimPredictor(
        model_path=args.model,
        device=args.device
    )
    
    main_window.resize(1000, 500)
    main_window.show()
    
    print("\n" + "="*80)
    print("🎮 Real-time Prediction System Started")
    print("="*80)
    print(f"📱 Sensor Port: {args.port}")
    print(f"🔧 Compute Device: {args.device}")
    print(f"🤖 Model File: {args.model}")
    print(f"\n📊 Shape Mapping (old dataset processed_shape_raw):")
    for idx, name in enumerate(main_window.shape_names):
        print(f"   {idx}: {name}")
    print("\n💡 Instructions:")
    print("   1. Model will provide more accurate prediction based on shape info")
    print("   2. Adjust 'Smooth' slider to reduce prediction jitter:")
    print("      - Lower values (0.0-0.3): Smoother, but slower response")
    print("      - Higher values (0.5-0.9): Faster response, but may jitter")
    print("      - Recommended: 0.3 (default)")
    print("   3. Adjust 'Threshold' slider to control prediction trigger:")
    print("      - Lower values (0.01-0.05): More sensitive, predicts on light contact")
    print("      - Higher values (0.10-0.20): More strict, requires significant contact")
    print("      - Recommended: 0.05 (default)")
    print("   4. Observe three windows:")
    print("      - Left: Sensor raw data (10×10)")
    print("      - Middle: Simple interpolation baseline (64×64, red)")
    print("      - Right: Our prediction (64×64, blue, smoothed)")
    print("      - Black background shown when no contact")
    print("="*80 + "\n")
    
    sys.exit(app.exec_())
