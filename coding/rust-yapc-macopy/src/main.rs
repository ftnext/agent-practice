use serde::{Deserialize, Serialize};
use ureq::Agent;

#[derive(Serialize, Deserialize)]
struct Message {
    role: String,
    content: String,
}

#[derive(Serialize)]
struct ChatCompletionsRequest {
    model: String,
    messages: Vec<Message>,
}

#[derive(Deserialize)]
struct ChatCompletionsResponse {
    choices: Vec<Choice>,
}

#[derive(Deserialize)]
struct Choice {
    message: Message,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let api_key = std::env::var("SAKURA_AI_API_KEY")?;
    let task = std::env::args()
        .nth(1)
        .ok_or("Task is required (e.g. 'Write FizzBuzz in Python')")?;

    let request = ChatCompletionsRequest {
        model: "gpt-oss-120b".to_string(),
        messages: vec![Message {
            role: "user".to_string(),
            content: task,
        }],
    };

    let config = Agent::config_builder().build();
    let agent = Agent::from(config);
    let response = agent
        .post("https://api.ai.sakura.ad.jp/v1/chat/completions")
        .header("Authorization", format!("Bearer {api_key}"))
        .header("Accept", "application/json")
        .send_json(&request)?
        .body_mut()
        .read_json::<ChatCompletionsResponse>()?;
    let choice = &response.choices[0];
    println!("{}", choice.message.content);
    Ok(())
}
