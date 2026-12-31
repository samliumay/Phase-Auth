// Prevents an additional console window on Windows in release builds.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() {
    // WebKitGTK's DMA-BUF renderer can draw a blank window under X11/XWayland on some GPUs.
    // Disable it before GTK/WebKit initializes unless explicitly configured by the user.
    #[cfg(target_os = "linux")]
    {
        let x11 = std::env::var_os("WAYLAND_DISPLAY").is_none()
            || std::env::var("GDK_BACKEND").is_ok_and(|b| b.starts_with("x11"));
        if x11 && std::env::var_os("WEBKIT_DISABLE_DMABUF_RENDERER").is_none() {
            // SAFETY: single-threaded at process entry before any threads are spawned.
            unsafe { std::env::set_var("WEBKIT_DISABLE_DMABUF_RENDERER", "1") };
        }
    }
    phase_auth_desktop_lib::run();
}
