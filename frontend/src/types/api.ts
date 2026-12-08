export type LanguageOption = "auto" | "english" | "msa" | "egyptian";

export interface SummarizeRequest {
  text: string;
  language: LanguageOption;
  num_beams?: number;
  max_summary_tokens?: number;
  repetition_penalty?: number;
  use_chunking?: boolean;
}

export interface SummarizeResponse {
  success: boolean;
  summary: string;
  language: string;
  detected_language: string;
  input_tokens: number;
  summary_tokens: number;
  max_input_tokens: number;
  max_summary_tokens: number;
  compression_ratio: number;
  chunks_used: number;
  processing_time_ms: number;
  model: string;
  warning?: string | null;
}

export interface TokenizeResponse {
  token_count: number;
  word_count: number;
  char_count: number;
  detected_language: string;
  max_input_tokens: number;
  max_chunked_input_tokens: number;
  exceeds_single_pass_limit: boolean;
  tokenizer_source: string;
}

export interface HealthResponse {
  status: "healthy" | "degraded" | string;
  app_name: string;
  version: string;
  model_loaded: boolean;
  tokenizer_loaded: boolean;
  winning_model: string;
  supported_languages: string[];
  device: {
    configured_device: string;
    active_device: string;
    cuda_available: boolean;
    device_name: string;
    precision: string;
  };
  detail?: string | null;
}

export interface ModelInfoResponse {
  model_name: string;
  architecture: string;
  winning_experiment: string;
  model_loaded: boolean;
  tokenizer_loaded: boolean;
  supported_languages: Array<{
    id: string;
    name: string;
    native_name: string;
    direction: "ltr" | "rtl";
    iso_code: string;
    prefix: string;
  }>;
  max_input_tokens: number;
  max_summary_tokens: number;
  max_chunked_input_tokens: number;
  training_sequence_lengths: {
    encoder_max_tokens: number;
    decoder_max_tokens: number;
  };
  generation_config: {
    num_beams: number;
    no_repeat_ngram_size: number;
    repetition_penalty: number;
    length_penalty: number;
    early_stopping: boolean;
  };
  evaluation_summary: {
    winning_experiment: string;
    training_hardware: string;
    training_samples: number;
    best_epoch: number;
    test_results: Record<
      string,
      {
        samples: number;
        rouge1: number;
        rouge2: number;
        rougeL: number;
        repetition_3gram_pct: number;
        novel_words_pct: number;
        compression_ratio: number;
      }
    >;
  };
  limitations: string[];
}
