use anyhow::{Context, Result};
use base64::{engine::general_purpose, Engine as _};
use clap::Parser;
use lexical_sort::natural_lexical_cmp;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use walkdir::WalkDir;

#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    #[arg(short, long)]
    path: String,

    #[arg(short, long, default_value = "qwen2.5vl:3b")]
    model: String,
}

#[derive(Serialize)]
struct OllamaRequest {
    model: String,
    prompt: String,
    stream: bool,
    images: Vec<String>, // Base64
}

#[derive(Deserialize)]
struct OllamaResponse {
    response: String,
    #[serde(default)]
    done: bool,
}

fn image_to_base64(path: &Path) -> Result<String> {
    let bytes = fs::read(path).context("Failed to read image file")?;
    Ok(general_purpose::STANDARD.encode(bytes))
}

fn get_sorted_images(dir_path: &str) -> Result<Vec<PathBuf>> {
    let mut images: Vec<PathBuf> = WalkDir::new(dir_path)
        .into_iter()
        .filter_map(|e| e.ok())
        .filter(|e| {
            let path = e.path();
            path.is_file()
                && path
                .extension()
                .and_then(|ext| ext.to_str())
                .map(|ext| ext.eq_ignore_ascii_case("webp"))
                .unwrap_or(false)
        })
        .map(|e| e.path().to_owned())
        .collect();

    // Natural sort (so 1.webp comes before 10.webp)
    images.sort_by(|a, b| {
        natural_lexical_cmp(
            a.file_name().unwrap().to_str().unwrap(),
            b.file_name().unwrap().to_str().unwrap(),
        )
    });

    Ok(images)
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    let client = Client::new();

    println!("📂 Scanning directory: {}", args.path);
    let images = get_sorted_images(&args.path)?;

    if images.is_empty() {
        println!("❌ No .webp images found in directory.");
        return Ok(());
    }

    println!("Found {} panels. Starting analysis with model '{}'...", images.len(), args.model);
    println!("---------------------------------------------------");

    for (index, img_path) in images.iter().enumerate() {
        let filename = img_path.file_name().unwrap().to_string_lossy();

        print!("[{}/{}] Analyzing {} ... ", index + 1, images.len(), filename);

        // 1. encode
        let b64_image = match image_to_base64(img_path) {
            Ok(img) => img,
            Err(e) => {
                println!("Error reading file: {}", e);
                continue;
            }
        };

        // 2. Prepare request
        // We ask for JSON-like output structure in the prompt to make it cleaner
        let prompt_text = "Analyze this manga panel. Describe the Emotion (e.g., Tense, Funny, Sad) and the Environment (e.g., City, Forest, Void). Keep it very brief.";

        let request_body = OllamaRequest {
            model: args.model.clone(),
            prompt: prompt_text.to_string(),
            stream: false,
            images: vec![b64_image],
        };

        // 3. send
        let res = client
            .post("http://localhost:11434/api/generate")
            .json(&request_body)
            .send()
            .await;

        match res {
            Ok(response) => {
                if response.status().is_success() {
                    let ollama_res: OllamaResponse = response.json().await?;
                    let clean_output = ollama_res.response.trim().replace("\n", " ");
                    println!("✅\n   -> {}", clean_output);
                } else {
                    println!("❌ API Error: {}", response.status());
                }
            }
            Err(e) => println!("❌ Connection Error: {}", e),
        }
    }

    println!("---------------------------------------------------");
    println!("🎉 Analysis Complete.");
    Ok(())
}