use std::fmt;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug)]
pub enum Error {
    Io(std::io::Error),
    Json(serde_json::Error),
    TomlDe(toml::de::Error),
    Shape(String),
    Tokenizer(String),
    Data(String),
    Backend(String),
    Config(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => write!(f, "I/O error: {e}"),
            Error::Json(e) => write!(f, "JSON error: {e}"),
            Error::TomlDe(e) => write!(f, "TOML parse error: {e}"),
            Error::Shape(s) => write!(f, "Shape error: {s}"),
            Error::Tokenizer(s) => write!(f, "Tokenizer error: {s}"),
            Error::Data(s) => write!(f, "Data error: {s}"),
            Error::Backend(s) => write!(f, "Backend error: {s}"),
            Error::Config(s) => write!(f, "Config error: {s}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error::Json(e)
    }
}

impl From<toml::de::Error> for Error {
    fn from(e: toml::de::Error) -> Self {
        Error::TomlDe(e)
    }
}
