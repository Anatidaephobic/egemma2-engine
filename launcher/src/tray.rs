//! The menu bar icon (macOS) / notification area icon (Windows). Linux has none in this version.

use futures::channel::mpsc::UnboundedSender;

use crate::Command;

/// Keeps the icon alive and lets the status line be updated.
pub struct Tray {
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    _icon: tray_icon::TrayIcon,
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    status: tray_icon::menu::MenuItem,
}

impl gpui::Global for Tray {}

impl Tray {
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    pub fn create(commands: UnboundedSender<Command>, shortcut: &str) -> anyhow::Result<Self> {
        use tray_icon::menu::{Menu, MenuEvent, MenuItem, PredefinedMenuItem};
        use tray_icon::{Icon, TrayIconBuilder};

        let status = MenuItem::with_id("status", "Checking your folders…", false, None);
        let open = MenuItem::with_id("open", format!("Search Files\t{shortcut}"), true, None);
        let settings = MenuItem::with_id("settings", "Settings…", true, None);
        let run = MenuItem::with_id("run", "Update Now", true, None);
        let quit = MenuItem::with_id("quit", "Quit egemma2", true, None);
        let menu = Menu::new();
        menu.append(&status)?;
        menu.append(&PredefinedMenuItem::separator())?;
        menu.append(&open)?;
        menu.append(&settings)?;
        menu.append(&run)?;
        menu.append(&PredefinedMenuItem::separator())?;
        menu.append(&quit)?;

        MenuEvent::set_event_handler(Some(std::sync::Arc::new(move |event: MenuEvent| {
            let command = match event.id.0.as_str() {
                "open" => Command::ToggleLauncher,
                "settings" => Command::OpenSettings,
                "run" => Command::RunWatch,
                "quit" => Command::Quit,
                _ => return,
            };
            let _ = commands.unbounded_send(command);
        })));

        let (rgba, size) = icon_pixels(cfg!(target_os = "macos"));
        let icon = Icon::from_rgba(rgba, size, size)?;
        let builder = TrayIconBuilder::new().with_id("egemma2").with_tooltip("egemma2");
        #[cfg(target_os = "macos")]
        let builder = builder.with_icon_templated(icon);
        #[cfg(not(target_os = "macos"))]
        let builder = builder.with_icon(icon);
        let built = builder
            .with_menu(Box::new(menu))
            .with_menu_on_left_click(true)
            .build()?;
        Ok(Self { _icon: built, status })
    }

    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    pub fn create(_commands: UnboundedSender<Command>, _shortcut: &str) -> anyhow::Result<Self> {
        anyhow::bail!("no menu bar icon on this system yet")
    }

    pub fn set_status(&self, _text: &str) {
        #[cfg(any(target_os = "macos", target_os = "windows"))]
        self.status.set_text(_text);
    }
}

/// A magnifying glass drawn in code so no image file has to ship. On a Mac it's a template image
/// (black, the system tints it); on Windows it's light blue so it shows on light and dark bars.
#[cfg_attr(not(any(target_os = "macos", target_os = "windows")), allow(dead_code))]
pub fn icon_pixels(template: bool) -> (Vec<u8>, u32) {
    const SIZE: u32 = 32;
    let (r, g, b) = if template { (0, 0, 0) } else { (0x74, 0xad, 0xe8) };
    let mut pixels = vec![0u8; (SIZE * SIZE * 4) as usize];
    let (cx, cy, radius, ring) = (13.0f32, 13.0f32, 8.5f32, 2.6f32);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
            let d = ((px - cx).powi(2) + (py - cy).powi(2)).sqrt();
            let ring_cover = (ring / 2.0 + 0.5 - (d - radius).abs()).clamp(0.0, 1.0);
            // Handle: a thick line from the ring towards the bottom-right corner.
            let (hx0, hy0, hx1, hy1) = (19.5f32, 19.5f32, 27.5f32, 27.5f32);
            let (vx, vy) = (hx1 - hx0, hy1 - hy0);
            let t = (((px - hx0) * vx + (py - hy0) * vy) / (vx * vx + vy * vy)).clamp(0.0, 1.0);
            let (qx, qy) = (hx0 + t * vx, hy0 + t * vy);
            let dh = ((px - qx).powi(2) + (py - qy).powi(2)).sqrt();
            let handle_cover = (3.4 / 2.0 + 0.5 - dh).clamp(0.0, 1.0);
            let alpha = ring_cover.max(handle_cover);
            let i = ((y * SIZE + x) * 4) as usize;
            pixels[i] = r;
            pixels[i + 1] = g;
            pixels[i + 2] = b;
            pixels[i + 3] = (alpha * 255.0).round() as u8;
        }
    }
    (pixels, SIZE)
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_icon_has_a_ring_and_a_handle() {
        let (pixels, size) = super::icon_pixels(true);
        assert_eq!(pixels.len(), (size * size * 4) as usize);
        let alpha = |x: u32, y: u32| pixels[((y * size + x) * 4 + 3) as usize];
        assert_eq!(alpha(13, 13), 0, "the middle of the lens is clear");
        assert!(alpha(13, 4) > 200, "the ring is drawn");
        assert!(alpha(25, 25) > 200, "the handle is drawn");
        assert_eq!(alpha(0, 31), 0);
    }
}
