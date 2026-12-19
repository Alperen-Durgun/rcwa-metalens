// Desktop window for rcwa-metalens. The window shows the same React interface that
// `rcwa-metalens serve` serves in a browser; the computations stay in the Python service.
// On start the app reuses a service already listening on 127.0.0.1:8765, otherwise it starts
// one with the project's Python and stops it again when the window closes.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::Duration;

use tauri::{Manager, RunEvent};

const PORT: u16 = 8765;

struct Service(Mutex<Option<Child>>);

fn listening() -> bool {
    let addr = SocketAddr::from(([127, 0, 0, 1], PORT));
    TcpStream::connect_timeout(&addr, Duration::from_millis(300)).is_ok()
}

fn home() -> PathBuf {
    PathBuf::from(std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")).unwrap_or_default())
}

/// The project folder: RCWA_PROJECT, else the path in ~/.rcwa_metalens/project (one line; the
/// installed app lives outside the clone), else the first folder above the executable (or the
/// working folder) that has the package `rcwa/` next to a `.venv`.
fn project_dir() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("RCWA_PROJECT") {
        return Some(PathBuf::from(p));
    }
    if let Ok(text) = std::fs::read_to_string(home().join(".rcwa_metalens").join("project")) {
        let p = PathBuf::from(text.trim().trim_start_matches('\u{feff}'));
        if p.join("rcwa").join("service.py").is_file() {
            return Some(p);
        }
    }
    let starts = [std::env::current_exe().ok(), std::env::current_dir().ok()];
    for start in starts.into_iter().flatten() {
        for dir in start.ancestors() {
            if dir.join("rcwa").join("service.py").is_file() && dir.join(".venv").is_dir() {
                return Some(dir.to_path_buf());
            }
        }
    }
    None
}

/// RCWA_PYTHON, else the project's virtual environment, else `python` on PATH.
fn python(project: Option<&Path>) -> PathBuf {
    if let Ok(p) = std::env::var("RCWA_PYTHON") {
        return PathBuf::from(p);
    }
    if let Some(dir) = project {
        for rel in [".venv/Scripts/python.exe", ".venv/bin/python"] {
            let p = dir.join(rel);
            if p.is_file() {
                return p;
            }
        }
    }
    PathBuf::from(if cfg!(windows) { "python" } else { "python3" })
}

fn jobs_root() -> PathBuf {
    if let Ok(p) = std::env::var("RCWA_JOBS") {
        return PathBuf::from(p);
    }
    home().join(".rcwa_metalens").join("jobs")
}

fn start_service() -> Option<Child> {
    if listening() {
        return None; // a service is already running (browser use, or another window): share it
    }
    let project = project_dir();
    let mut cmd = Command::new(python(project.as_deref()));
    cmd.args(["-m", "rcwa.cli", "serve", "--port", &PORT.to_string(), "--root"])
        .arg(jobs_root())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    if let Some(dir) = &project {
        cmd.current_dir(dir); // validation/ is found next to the package
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW: no console window next to the app
    }
    match cmd.spawn() {
        Ok(child) => Some(child),
        Err(e) => {
            eprintln!("could not start the rcwa-metalens service: {e}");
            None // the window explains that the service is not reachable
        }
    }
}

fn main() {
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_opener::init())
        .setup(|app| {
            app.manage(Service(Mutex::new(start_service())));
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building the rcwa-metalens window");

    app.run(|handle, event| {
        if let RunEvent::Exit = event {
            if let Some(state) = handle.try_state::<Service>() {
                if let Some(mut child) = state.0.lock().unwrap().take() {
                    // Only the service this window started; job processes keep running and are
                    // picked up again (or marked failed) by the next service.
                    let _ = child.kill();
                    let _ = child.wait();
                }
            }
        }
    });
}
