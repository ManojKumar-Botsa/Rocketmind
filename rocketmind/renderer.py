"""
Pygame Renderer for RocketMind RL.
Provides interactive 2D visualization, telemetry HUD, dynamic thruster plumes,
RCS puffs, landing pad markers, and keyboard event handling for manual control.
Supports both Earth and Moon environment visual themes.
"""

import math
import os
from typing import Dict, Optional, Tuple
import numpy as np

# Ensure pygame runs smoothly even if display is not present (headless / dummy video driver)
try:
    import pygame
except ImportError:
    pygame = None

from rocketmind.config import RocketConfig
from rocketmind.physics import RocketPhysics, RocketState


class RocketRenderer:
    """
    Renders the RocketMind simulation using Pygame with a modern space-themed visual presentation.
    Automatically adapts visuals based on the environment configured in RocketConfig
    (Earth: atmospheric gradient sky; Moon: pure-black vacuum sky with lunar regolith terrain).
    """

    def __init__(self, config: RocketConfig = None, width: int = 1000, height: int = 750, render_fps: int = 30):
        self.cfg = config if config is not None else RocketConfig()
        self.screen_width = width
        self.screen_height = height
        self.render_fps = render_fps

        self.screen: Optional["pygame.Surface"] = None
        self.clock: Optional["pygame.time.Clock"] = None
        self.font_large = None
        self.font_med = None
        self.font_small = None
        self.font_tiny = None

        # World to Screen mapping parameters
        self.scale = 3.2  # pixels per meter
        self.origin_screen_x = self.screen_width // 2
        self.origin_screen_y = self.screen_height - 90  # ground line at y = 660

        # Detect environment for visual theming
        self.is_moon = (self.cfg.environment == "moon")

        # Starfield background (pre-generated, denser for Moon vacuum)
        rng = np.random.default_rng(42)
        num_stars = 220 if self.is_moon else 120
        self.stars = [
            (
                int(rng.integers(0, self.screen_width)),
                int(rng.integers(0, self.origin_screen_y)),
                int(rng.integers(1, 3)),
                int(rng.integers(140, 255)),
            )
            for _ in range(num_stars)
        ]

        # Pre-generate lunar craters for Moon theme
        self.craters = []
        if self.is_moon:
            crater_rng = np.random.default_rng(99)
            for _ in range(18):
                cx = int(crater_rng.integers(20, self.screen_width - 20))
                cy = int(crater_rng.integers(self.origin_screen_y + 5, self.screen_height - 10))
                cr = int(crater_rng.integers(4, 18))
                shade = int(crater_rng.integers(55, 85))
                self.craters.append((cx, cy, cr, shade))

        self.initialized = False

    def init_display(self):
        """Initializes Pygame window and fonts."""
        if self.initialized:
            return

        if pygame is None:
            raise RuntimeError("Pygame is not installed. Please install pygame to enable rendering.")

        if not pygame.get_init():
            pygame.init()

        if not pygame.font.get_init():
            pygame.font.init()

        self.screen = pygame.display.set_mode((self.screen_width, self.screen_height))

        env_label = "Moon" if self.is_moon else "Earth"
        pygame.display.set_caption(f"RocketMind RL — {env_label} Landing Simulator")
        self.clock = pygame.time.Clock()

        # Initialize fonts
        try:
            self.font_large = pygame.font.SysFont("Consolas", 22, bold=True)
            self.font_med = pygame.font.SysFont("Consolas", 16, bold=True)
            self.font_small = pygame.font.SysFont("Consolas", 13)
            self.font_tiny = pygame.font.SysFont("Consolas", 11)
        except Exception:
            self.font_large = pygame.font.Font(None, 24)
            self.font_med = pygame.font.Font(None, 18)
            self.font_small = pygame.font.Font(None, 15)
            self.font_tiny = pygame.font.Font(None, 13)

        self.initialized = True

    def world_to_screen(self, x: float, y: float) -> Tuple[int, int]:
        """Convert world coordinates (meters) to screen pixel coordinates."""
        sx = int(self.origin_screen_x + (x - self.cfg.pad_x) * self.scale)
        sy = int(self.origin_screen_y - y * self.scale)
        return sx, sy

    def _draw_background_earth(self):
        """Draws Earth atmospheric gradient sky."""
        for y_idx in range(self.screen_height):
            ratio = y_idx / float(self.screen_height)
            # Interpolate from deep dark blue/space (10, 14, 28) to dusk horizon (24, 32, 54)
            r = int(10 + ratio * 18)
            g = int(14 + ratio * 20)
            b = int(28 + ratio * 32)
            pygame.draw.line(self.screen, (r, g, b), (0, y_idx), (self.screen_width, y_idx))

    def _draw_background_moon(self):
        """Draws pure-black vacuum sky for Moon environment."""
        self.screen.fill((2, 2, 6))

    def _draw_ground_earth(self):
        """Draws Earth terrain and ground line."""
        ground_y = self.origin_screen_y
        pygame.draw.rect(
            self.screen,
            (35, 42, 52),
            (0, ground_y, self.screen_width, self.screen_height - ground_y),
        )
        # Ground surface highlight line
        pygame.draw.line(self.screen, (60, 75, 95), (0, ground_y), (self.screen_width, ground_y), 2)

    def _draw_ground_moon(self):
        """Draws lunar regolith terrain with craters."""
        ground_y = self.origin_screen_y
        # Lunar regolith base color (grey-tan)
        pygame.draw.rect(
            self.screen,
            (90, 85, 78),
            (0, ground_y, self.screen_width, self.screen_height - ground_y),
        )
        # Slightly lighter surface strip
        pygame.draw.rect(
            self.screen,
            (105, 100, 92),
            (0, ground_y, self.screen_width, 4),
        )
        # Surface horizon line
        pygame.draw.line(self.screen, (130, 125, 115), (0, ground_y), (self.screen_width, ground_y), 2)

        # Draw pre-generated craters
        for cx, cy, cr, shade in self.craters:
            pygame.draw.circle(self.screen, (shade, shade - 5, shade - 10), (cx, cy), cr)
            # Inner highlight for 3D crater rim effect
            if cr > 6:
                pygame.draw.circle(self.screen, (shade + 15, shade + 10, shade + 5), (cx - 1, cy - 1), max(2, cr - 3), 1)

    def render(
        self,
        physics: RocketPhysics,
        action: np.ndarray,
        reward: float,
        total_reward: float,
        step_count: int,
        status_text: str = "IN FLIGHT",
        mode_text: str = "AGENT (PPO)",
        is_paused: bool = False,
    ) -> Optional[np.ndarray]:
        """Draws one frame of the simulation and returns RGB array if required."""
        self.init_display()

        # 1. Background (environment-aware)
        if self.is_moon:
            self._draw_background_moon()
        else:
            self._draw_background_earth()

        # 2. Draw Stars
        for sx, sy, size, brightness in self.stars:
            pygame.draw.circle(self.screen, (brightness, brightness, brightness), (sx, sy), size)

        # 3. Ground and Terrain (environment-aware)
        if self.is_moon:
            self._draw_ground_moon()
        else:
            self._draw_ground_earth()

        # 4. Landing Pad
        ground_y = self.origin_screen_y
        pad_half_w = (self.cfg.pad_width / 2.0) * self.scale
        pad_left = int(self.origin_screen_x - pad_half_w)
        pad_right = int(self.origin_screen_x + pad_half_w)
        pad_top = ground_y - 4
        pad_height = 8

        # Pad base color varies by environment
        pad_color = (120, 115, 110) if self.is_moon else (80, 85, 95)
        pygame.draw.rect(
            self.screen,
            pad_color,
            (pad_left, pad_top, int(pad_half_w * 2), pad_height),
            border_radius=2,
        )

        # Hazard stripes on pad
        stripe_w = 6
        stripe_color = (255, 200, 50) if self.is_moon else (230, 180, 30)
        for sx in range(pad_left + 4, pad_right - 4, stripe_w * 2):
            pygame.draw.polygon(
                self.screen,
                stripe_color,
                [(sx, pad_top), (sx + stripe_w, pad_top), (sx + stripe_w - 2, pad_top + pad_height), (sx - 2, pad_top + pad_height)],
            )

        # Pad beacon lights
        beacon_color = (60, 255, 180) if status_text == "LANDED SAFELY" else (255, 90, 60) if status_text == "CRASHED" else (0, 220, 255)
        pygame.draw.circle(self.screen, beacon_color, (pad_left, pad_top + 2), 4)
        pygame.draw.circle(self.screen, beacon_color, (pad_right, pad_top + 2), 4)

        # Target center crosshair on pad
        pygame.draw.line(self.screen, (255, 255, 255), (self.origin_screen_x, pad_top - 6), (self.origin_screen_x, pad_top + pad_height + 2), 2)

        # 5. Draw Rocket and Plumes
        state = physics.state
        throttle = float(action[0]) if action is not None else 0.0
        torque_cmd = float(action[1]) if action is not None else 0.0
        self._draw_rocket(state, throttle, torque_cmd)

        # 6. Telemetry HUD
        self._draw_hud(state, throttle, torque_cmd, reward, total_reward, step_count, status_text, mode_text, is_paused)

        pygame.event.pump()
        pygame.display.flip()
        if self.clock is not None:
            self.clock.tick(self.render_fps)

        return None

    def _draw_rocket(self, state: RocketState, throttle: float, torque_cmd: float):
        """Draws rocket body, nose cone, landing legs, RCS puffs, and main plume."""
        # Screen position of rocket touchdown point (base of rocket legs)
        base_sx, base_sy = self.world_to_screen(state.x, state.y)

        # Rocket visual dimensions
        body_h = self.cfg.rocket_height * self.scale  # ~32 pixels
        body_w = self.cfg.rocket_width * self.scale * 1.5  # ~10 pixels
        half_w = body_w / 2.0

        # Center of rocket body
        theta = state.theta
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)

        # Transform relative (dx, dy) where (0,0) is base of rocket, dy points along body axis
        def transform_pt(rx, ry):
            # Body heading: dy moves in direction [sin(theta), cos(theta)] in world
            # In screen coords: screen_x increases right, screen_y increases down!
            # world dy -> screen -dy * cos_t, screen_x + dy * sin_t
            # world dx -> screen dx * cos_t, screen_y + dx * sin_t
            sx = base_sx + (rx * cos_t + ry * sin_t)
            sy = base_sy - (ry * cos_t - rx * sin_t)
            return (int(sx), int(sy))

        # 1. Main Thruster Plume
        if throttle > 0.02 and state.fuel_mass > 0:
            flame_len = (15.0 + 35.0 * throttle) * (0.85 + 0.3 * np.random.rand())
            flame_w = half_w * 0.9

            # Outer orange plume
            p_base_l = transform_pt(-flame_w * 0.8, 0)
            p_base_r = transform_pt(flame_w * 0.8, 0)
            p_tip = transform_pt(0, -flame_len)
            pygame.draw.polygon(self.screen, (255, 120, 20), [p_base_l, p_base_r, p_tip])

            # Inner bright yellow/cyan core
            core_len = flame_len * 0.6
            p_c_l = transform_pt(-flame_w * 0.4, 0)
            p_c_r = transform_pt(flame_w * 0.4, 0)
            p_c_tip = transform_pt(0, -core_len)
            pygame.draw.polygon(self.screen, (255, 240, 160), [p_c_l, p_c_r, p_c_tip])

        # 2. RCS Thruster Puffs (at top of rocket)
        rcs_y = body_h * 0.85
        if abs(torque_cmd) > 0.1:
            puff_dir = 1 if torque_cmd > 0 else -1
            puff_len = 10.0 * abs(torque_cmd)
            rcs_start = transform_pt(puff_dir * half_w, rcs_y)
            rcs_end = transform_pt(puff_dir * (half_w + puff_len), rcs_y)
            pygame.draw.line(self.screen, (200, 240, 255), rcs_start, rcs_end, 3)

        # 3. Rocket Fuselage (Body rectangle)
        p1 = transform_pt(-half_w, 0)
        p2 = transform_pt(half_w, 0)
        p3 = transform_pt(half_w, body_h * 0.75)
        p4 = transform_pt(-half_w, body_h * 0.75)
        pygame.draw.polygon(self.screen, (220, 225, 235), [p1, p2, p3, p4])
        pygame.draw.polygon(self.screen, (100, 110, 130), [p1, p2, p3, p4], 1)

        # Black interstage stripe
        s_y1 = body_h * 0.35
        s_y2 = body_h * 0.45
        sp1 = transform_pt(-half_w, s_y1)
        sp2 = transform_pt(half_w, s_y1)
        sp3 = transform_pt(half_w, s_y2)
        sp4 = transform_pt(-half_w, s_y2)
        pygame.draw.polygon(self.screen, (40, 45, 55), [sp1, sp2, sp3, sp4])

        # 4. Nose Cone (Aerodynamic fairing)
        nose_base_l = transform_pt(-half_w, body_h * 0.75)
        nose_base_r = transform_pt(half_w, body_h * 0.75)
        nose_tip = transform_pt(0, body_h)
        pygame.draw.polygon(self.screen, (240, 245, 255), [nose_base_l, nose_base_r, nose_tip])
        pygame.draw.polygon(self.screen, (100, 110, 130), [nose_base_l, nose_base_r, nose_tip], 1)

        # 5. Landing Legs (deployed)
        leg_span = half_w * 2.0
        leg_l_top = transform_pt(-half_w, body_h * 0.2)
        leg_l_foot = transform_pt(-leg_span, 0)
        leg_r_top = transform_pt(half_w, body_h * 0.2)
        leg_r_foot = transform_pt(leg_span, 0)
        pygame.draw.line(self.screen, (150, 160, 175), leg_l_top, leg_l_foot, 2)
        pygame.draw.line(self.screen, (150, 160, 175), leg_r_top, leg_r_foot, 2)

        # Engine nozzle bell
        nozzle_top_l = transform_pt(-half_w * 0.4, 0)
        nozzle_top_r = transform_pt(half_w * 0.4, 0)
        nozzle_bot_l = transform_pt(-half_w * 0.6, -body_h * 0.08)
        nozzle_bot_r = transform_pt(half_w * 0.6, -body_h * 0.08)
        pygame.draw.polygon(self.screen, (60, 65, 75), [nozzle_top_l, nozzle_top_r, nozzle_bot_r, nozzle_bot_l])

    def _draw_hud(
        self,
        state: RocketState,
        throttle: float,
        torque_cmd: float,
        reward: float,
        total_reward: float,
        step_count: int,
        status_text: str,
        mode_text: str,
        is_paused: bool,
    ):
        """Renders sleek glassmorphic telemetry panels and gauges."""
        # Top Left Telemetry Panel
        panel_w = 360
        panel_h = 240
        panel_surface = pygame.Surface((panel_w, panel_h), pygame.SRCALPHA)
        # Semi-transparent dark glass panel
        panel_surface.fill((16, 22, 36, 210))
        self.screen.blit(panel_surface, (15, 15))
        pygame.draw.rect(self.screen, (50, 70, 100), (15, 15, panel_w, panel_h), 1, border_radius=6)

        # Header Title and Mode Badge
        title_surf = self.font_large.render("ROCKETMIND RL", True, (255, 255, 255))
        self.screen.blit(title_surf, (25, 24))

        mode_color = (80, 200, 255) if "AGENT" in mode_text else (255, 180, 50)
        mode_badge = self.font_small.render(f"[{mode_text}]", True, mode_color)
        self.screen.blit(mode_badge, (200, 28))

        # Environment Badge (Earth / Moon)
        env_label = self.cfg.environment.upper()
        env_color = (200, 180, 120) if self.is_moon else (100, 200, 255)
        env_badge = self.font_med.render(f"ENV: {env_label}  (g={self.cfg.gravity:.2f} m/s²)", True, env_color)
        self.screen.blit(env_badge, (25, 50))

        # Status text
        status_color = (
            (80, 255, 140) if "SAFE" in status_text or "SUCCESS" in status_text
            else (255, 75, 75) if "CRASH" in status_text or "BOUNDS" in status_text
            else (255, 220, 90) if is_paused
            else (180, 210, 240)
        )
        display_status = "PAUSED" if is_paused else status_text
        status_surf = self.font_med.render(f"STATUS: {display_status}", True, status_color)
        self.screen.blit(status_surf, (25, 70))

        # Telemetry metrics
        pad_dist = abs(state.x - self.cfg.pad_x)
        dist_color = (120, 255, 150) if pad_dist <= self.cfg.success_max_pad_dist else (255, 255, 255)
        
        vy_color = (120, 255, 150) if abs(state.vy) <= self.cfg.success_max_vy else (255, 100, 100) if state.y < 20 else (255, 255, 255)
        vx_color = (120, 255, 150) if abs(state.vx) <= self.cfg.success_max_vx else (255, 255, 255)
        theta_deg = math.degrees(state.theta)
        theta_color = (120, 255, 150) if abs(state.theta) <= self.cfg.success_max_theta_rad else (255, 100, 100)

        lines = [
            (f"Altitude (Y): {state.y:6.1f} m", (230, 235, 245)),
            (f"Pad Dist (X): {state.x:+6.1f} m  (Limit: {self.cfg.success_max_pad_dist:.1f}m)", dist_color),
            (f"Vert Speed  : {state.vy:+6.2f} m/s (Limit: 2.5m/s)", vy_color),
            (f"Horiz Speed : {state.vx:+6.2f} m/s (Limit: 1.5m/s)", vx_color),
            (f"Body Tilt   : {theta_deg:+6.1f}\u00b0   (Limit: 8.0\u00b0)", theta_color),
            (f"Spin Rate   : {math.degrees(state.omega):+6.1f}\u00b0/s", (210, 220, 235)),
        ]

        y_offset = 96
        for text, color in lines:
            t_surf = self.font_small.render(text, True, color)
            self.screen.blit(t_surf, (25, y_offset))
            y_offset += 19

        # Top Right Performance / Gauges Panel
        r_panel_w = 280
        r_panel_h = 220
        r_panel_x = self.screen_width - r_panel_w - 15
        r_surface = pygame.Surface((r_panel_w, r_panel_h), pygame.SRCALPHA)
        r_surface.fill((16, 22, 36, 210))
        self.screen.blit(r_surface, (r_panel_x, 15))
        pygame.draw.rect(self.screen, (50, 70, 100), (r_panel_x, 15, r_panel_w, r_panel_h), 1, border_radius=6)

        # Fuel Gauge
        fuel_ratio = float(np.clip(state.fuel_mass / self.cfg.initial_fuel_mass, 0.0, 1.0))
        f_surf = self.font_small.render(f"FUEL: {state.fuel_mass:5.1f} kg ({fuel_ratio*100:3.0f}%)", True, (240, 245, 255))
        self.screen.blit(f_surf, (r_panel_x + 15, 25))

        gauge_w = 240
        gauge_h = 14
        gauge_x = r_panel_x + 15
        pygame.draw.rect(self.screen, (40, 45, 60), (gauge_x, 44, gauge_w, gauge_h), border_radius=3)
        fuel_color = (70, 230, 140) if fuel_ratio > 0.4 else (255, 200, 40) if fuel_ratio > 0.15 else (255, 70, 70)
        pygame.draw.rect(self.screen, fuel_color, (gauge_x, 44, int(gauge_w * fuel_ratio), gauge_h), border_radius=3)

        # Throttle Gauge
        th_surf = self.font_small.render(f"THROTTLE: {throttle*100:3.0f}%", True, (240, 245, 255))
        self.screen.blit(th_surf, (r_panel_x + 15, 66))
        pygame.draw.rect(self.screen, (40, 45, 60), (gauge_x, 85, gauge_w, gauge_h), border_radius=3)
        pygame.draw.rect(self.screen, (255, 140, 40), (gauge_x, 85, int(gauge_w * np.clip(throttle, 0, 1)), gauge_h), border_radius=3)

        # Torque Indicator
        tq_surf = self.font_small.render(f"TORQUE CMD: {torque_cmd:+4.2f}", True, (240, 245, 255))
        self.screen.blit(tq_surf, (r_panel_x + 15, 107))
        pygame.draw.rect(self.screen, (40, 45, 60), (gauge_x, 126, gauge_w, gauge_h), border_radius=3)
        # Center line for zero torque
        center_x = gauge_x + gauge_w // 2
        pygame.draw.line(self.screen, (100, 120, 140), (center_x, 126), (center_x, 126 + gauge_h), 2)
        tq_fill_w = int((gauge_w / 2.0) * np.clip(torque_cmd, -1, 1))
        if tq_fill_w > 0:
            pygame.draw.rect(self.screen, (80, 200, 255), (center_x, 126, tq_fill_w, gauge_h))
        elif tq_fill_w < 0:
            pygame.draw.rect(self.screen, (80, 200, 255), (center_x + tq_fill_w, 126, -tq_fill_w, gauge_h))

        # Reward and Steps
        rew_surf = self.font_small.render(f"Step Rew: {reward:+6.2f} | Total: {total_reward:+6.1f}", True, (220, 230, 245))
        self.screen.blit(rew_surf, (r_panel_x + 15, 154))
        step_surf = self.font_small.render(f"Step: {step_count}/{self.cfg.max_steps}", True, (180, 195, 215))
        self.screen.blit(step_surf, (r_panel_x + 15, 178))

        # Bottom Controls Banner
        bar_y = self.screen_height - 36
        banner_surf = pygame.Surface((self.screen_width, 36), pygame.SRCALPHA)
        banner_surf.fill((10, 14, 24, 230))
        self.screen.blit(banner_surf, (0, bar_y))
        pygame.draw.line(self.screen, (40, 55, 80), (0, bar_y), (self.screen_width, bar_y), 1)

        controls_text = "[SPACE] Pause/Resume  |  [R] Reset  |  [M] Toggle Agent/Manual  |  Manual: [W/UP] Throttle, [A/D] Steer  |  [ESC] Quit"
        c_surf = self.font_tiny.render(controls_text, True, (160, 185, 215))
        self.screen.blit(c_surf, (self.screen_width // 2 - c_surf.get_width() // 2, bar_y + 11))

    def close(self):
        """Closes Pygame display and cleans up resources."""
        if self.initialized and pygame is not None:
            pygame.display.quit()
            pygame.quit()
            self.initialized = False
