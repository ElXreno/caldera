use crate::dialect::{ChatDialect, ToolDefinition};
use crate::glimmer::{GlimmerFramingIds, GlimmerParser};
use crate::schema::validate_json_schema;
use crate::{ConservativeLoopBreaker, LoopAction, LoopBreakerMode};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone)]
pub struct ToolParserConfig {
    pub dialect: ChatDialect,
    pub tools: Vec<ToolDefinition>,
    pub loop_breaker_mode: LoopBreakerMode,
    pub max_tool_retries: u8,
    pub retry_temperature: f32,
    pub tool_id_prefix: String,
    pub stream_tools: bool,
    pub json_answer: bool,
    pub stop_on_tool_prefix: bool,
    pub enable_thinking: bool,
    pub glimmer_framing_ids: GlimmerFramingIds,
}

impl ToolParserConfig {
    pub fn new(dialect: ChatDialect) -> Self {
        Self {
            dialect,
            tools: Vec::new(),
            loop_breaker_mode: LoopBreakerMode::Observe,
            max_tool_retries: 1,
            retry_temperature: 0.3,
            tool_id_prefix: "call_".to_string(),
            stream_tools: true,
            json_answer: false,
            stop_on_tool_prefix: false,
            enable_thinking: true,
            glimmer_framing_ids: GlimmerFramingIds::default(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParsedToolCall {
    pub index: usize,
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ParseEvent {
    ThinkingDelta(String),
    TextDelta(String),
    ToolCallStart {
        index: usize,
        id: String,
        name: String,
    },
    ToolCallArgsDelta {
        index: usize,
        id: String,
        delta: String,
    },
    ToolCallComplete(ParsedToolCall),
    ToolCallAborted {
        had_prior_output: bool,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum RecoveryAction {
    None,
    Observed,
    StopSequence,
    NudgeBanToken(u32),
    ForceCloseThinkAndRollback {
        rollback_tokens: usize,
    },
    RollbackAndRetryTool {
        rollback_tokens: usize,
        retry_temperature: f32,
    },
    AbortToolCall {
        had_prior_output: bool,
    },
    TerminateLoop,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StepOutcome {
    pub events: Vec<ParseEvent>,
    pub recovery: RecoveryAction,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MistralToolMode {
    Detecting,
    JsonArray,
    JsonObject,
    ArgsSyntax,
}

#[derive(Debug, Clone)]
enum ParserState {
    Normal,
    Thinking {
        close_tag: &'static str,
    },
    BufferingTaggedTool {
        buf: String,
    },
    BufferingMistralTool {
        buf: String,
        mode: MistralToolMode,
        array_emitted_any: bool,
    },
}

pub struct StreamingToolParser {
    config: ToolParserConfig,
    state: ParserState,
    pending: String,
    next_tool_index: usize,
    had_prior_output: bool,
    saw_turn_content: bool,
    tool_tokens_buffered: usize,
    tool_nudges_used: u8,
    tool_retries_used: u8,
    loop_breaker: ConservativeLoopBreaker,
    glimmer: Option<GlimmerParser>,
}

impl StreamingToolParser {
    pub fn new(config: ToolParserConfig) -> Self {
        let loop_breaker = ConservativeLoopBreaker::new(config.loop_breaker_mode);
        let glimmer = if config.dialect == ChatDialect::MuseGlimmer {
            Some(
                GlimmerParser::new(
                    config.enable_thinking,
                    config.tools.clone(),
                    config.stream_tools,
                )
                .with_tool_id_prefix(config.tool_id_prefix.clone())
                .with_json_answer(config.json_answer)
                .with_stop_on_tool_prefix(config.stop_on_tool_prefix)
                .with_framing_ids(config.glimmer_framing_ids),
            )
        } else {
            None
        };
        Self {
            config,
            state: ParserState::Normal,
            pending: String::new(),
            next_tool_index: 0,
            had_prior_output: false,
            saw_turn_content: false,
            tool_tokens_buffered: 0,
            tool_nudges_used: 0,
            tool_retries_used: 0,
            loop_breaker,
            glimmer,
        }
    }

    pub fn from_rendered_prompt(config: ToolParserConfig, rendered_prompt: &str) -> Self {
        let dialect = config.dialect;
        let enable_thinking = config.enable_thinking;
        let mut parser = Self::new(config);
        if dialect == ChatDialect::MuseGlimmer && rendered_prompt.ends_with(" to=user<|message|>") {
            if let Some(ref mut g) = parser.glimmer {
                g.start_in_content();
            }
        } else if enable_thinking
            && let Some(close_tag) = unclosed_think_close_tag(dialect, rendered_prompt)
        {
            parser.start_in_thinking(close_tag);
        }
        parser
    }

    pub fn start_in_thinking(&mut self, close_tag: &'static str) {
        self.state = ParserState::Thinking { close_tag };
    }

    pub fn force_exit_thinking(&mut self) {
        if let Some(ref mut g) = self.glimmer {
            g.start_in_content();
        } else if matches!(self.state, ParserState::Thinking { .. }) {
            self.state = ParserState::Normal;
            self.pending.clear();
        }
        self.loop_breaker.reset();
    }

    pub fn loop_breaker_mut(&mut self) -> &mut ConservativeLoopBreaker {
        &mut self.loop_breaker
    }

    pub fn in_thinking(&self) -> bool {
        if let Some(ref g) = self.glimmer {
            return g.in_thinking();
        }
        matches!(self.state, ParserState::Thinking { .. })
    }

    pub fn active_think_close_tag(&self) -> Option<&'static str> {
        if let Some(ref g) = self.glimmer {
            return if g.in_thinking() {
                Some("<|eom|><|start|>assistant to=user<|message|>")
            } else {
                None
            };
        }
        match self.state {
            ParserState::Thinking { close_tag } => Some(close_tag),
            _ => None,
        }
    }

    pub fn in_tool_call(&self) -> bool {
        if let Some(ref g) = self.glimmer {
            return g.in_tool_call();
        }
        matches!(
            self.state,
            ParserState::BufferingTaggedTool { .. } | ParserState::BufferingMistralTool { .. }
        )
    }

    pub fn had_prior_output(&self) -> bool {
        self.had_prior_output
    }

    pub fn tool_tokens_buffered(&self) -> usize {
        self.tool_tokens_buffered
    }

    fn can_open_think_now(&self) -> bool {
        self.config.enable_thinking && !self.saw_turn_content
    }

    pub fn observe_token(&mut self, token: u32, p_max: f32, text: &str) -> StepOutcome {
        if let Some(ref mut g) = self.glimmer {
            let events = g.feed_token(token, text);
            if events.iter().any(|e| {
                matches!(
                    e,
                    ParseEvent::TextDelta(_)
                        | ParseEvent::ToolCallStart { .. }
                        | ParseEvent::ToolCallComplete(_)
                )
            }) {
                self.had_prior_output = true;
            }
            if g.hit_tool_prefix_stop() {
                return StepOutcome {
                    events,
                    recovery: RecoveryAction::StopSequence,
                };
            }
            let lb_action = self
                .loop_breaker
                .observe_generated(token, p_max, g.in_thinking());
            let recovery = match lb_action {
                LoopAction::None => RecoveryAction::None,
                LoopAction::Observed => RecoveryAction::Observed,
                LoopAction::NudgeBanToken(tok) => RecoveryAction::NudgeBanToken(tok),
                LoopAction::ForceCloseAndRollback { rollback_tokens } => {
                    if g.in_thinking() {
                        RecoveryAction::ForceCloseThinkAndRollback { rollback_tokens }
                    } else {
                        RecoveryAction::TerminateLoop
                    }
                }
                LoopAction::Terminate => RecoveryAction::TerminateLoop,
            };
            return StepOutcome { events, recovery };
        }
        let was_in_tool = self.in_tool_call();
        let mut events = Vec::new();
        let mut recovery = self.push_text_internal(text, &mut events);

        if self.in_tool_call() {
            let has_buffered_bytes = match &self.state {
                ParserState::BufferingTaggedTool { buf } => !buf.is_empty(),
                ParserState::BufferingMistralTool { buf, .. } => !buf.is_empty(),
                _ => false,
            };
            if was_in_tool || has_buffered_bytes {
                self.tool_tokens_buffered += 1;
            }
        } else if was_in_tool {
            self.tool_tokens_buffered = 0;
        }

        if recovery != RecoveryAction::None {
            return StepOutcome { events, recovery };
        }

        let lb_action = self
            .loop_breaker
            .observe_generated(token, p_max, self.in_thinking());

        recovery = match lb_action {
            LoopAction::None => RecoveryAction::None,
            LoopAction::Observed => RecoveryAction::Observed,
            LoopAction::NudgeBanToken(tok) => {
                if self.in_tool_call() {
                    if self.tool_nudges_used < 2 {
                        self.tool_nudges_used += 1;
                        RecoveryAction::NudgeBanToken(tok)
                    } else {
                        self.escalate_tool_failure(&mut events)
                    }
                } else {
                    RecoveryAction::NudgeBanToken(tok)
                }
            }
            LoopAction::ForceCloseAndRollback { rollback_tokens } => {
                if self.in_tool_call() {
                    self.escalate_tool_failure(&mut events)
                } else if self.in_thinking() {
                    RecoveryAction::ForceCloseThinkAndRollback { rollback_tokens }
                } else {
                    RecoveryAction::TerminateLoop
                }
            }
            LoopAction::Terminate => {
                if self.in_tool_call() {
                    self.escalate_tool_failure(&mut events)
                } else {
                    RecoveryAction::TerminateLoop
                }
            }
        };

        StepOutcome { events, recovery }
    }

    pub fn push_text(&mut self, text: &str) -> StepOutcome {
        if let Some(ref mut g) = self.glimmer {
            let events = g.feed(text);
            let recovery = if g.hit_tool_prefix_stop() {
                RecoveryAction::StopSequence
            } else {
                RecoveryAction::None
            };
            return StepOutcome { events, recovery };
        }
        let mut events = Vec::new();
        let recovery = self.push_text_internal(text, &mut events);
        StepOutcome { events, recovery }
    }

    pub fn finish(&mut self) -> Vec<ParseEvent> {
        if let Some(ref mut g) = self.glimmer {
            return g.finish();
        }
        let mut events = Vec::new();
        match &mut self.state {
            ParserState::Normal => {
                if !self.pending.is_empty() {
                    let tail = std::mem::take(&mut self.pending);
                    self.had_prior_output = true;
                    events.push(ParseEvent::TextDelta(tail));
                }
            }
            ParserState::Thinking { .. } => {
                if !self.pending.is_empty() {
                    let tail = std::mem::take(&mut self.pending);
                    events.push(ParseEvent::ThinkingDelta(tail));
                }
                self.state = ParserState::Normal;
            }
            ParserState::BufferingTaggedTool { buf } => {
                buf.clear();
                self.tool_tokens_buffered = 0;
                self.state = ParserState::Normal;
                events.push(ParseEvent::ToolCallAborted {
                    had_prior_output: self.had_prior_output,
                });
            }
            ParserState::BufferingMistralTool {
                buf,
                mode,
                array_emitted_any,
            } => {
                let trimmed = buf.trim();
                let clean_array_end =
                    *mode == MistralToolMode::JsonArray && *array_emitted_any && trimmed == "]";
                buf.clear();
                self.tool_tokens_buffered = 0;
                self.state = ParserState::Normal;
                if !clean_array_end {
                    events.push(ParseEvent::ToolCallAborted {
                        had_prior_output: self.had_prior_output,
                    });
                }
            }
        }
        events
    }

    fn escalate_tool_failure(&mut self, events: &mut Vec<ParseEvent>) -> RecoveryAction {
        if self.tool_retries_used < self.config.max_tool_retries {
            let rollback_tokens = self.tool_tokens_buffered;
            self.tool_retries_used += 1;
            self.tool_nudges_used = 0;
            self.tool_tokens_buffered = 0;
            self.loop_breaker.reset();
            match &mut self.state {
                ParserState::BufferingTaggedTool { buf } => buf.clear(),
                ParserState::BufferingMistralTool {
                    buf,
                    mode,
                    array_emitted_any,
                } => {
                    buf.clear();
                    *mode = MistralToolMode::Detecting;
                    *array_emitted_any = false;
                }
                _ => {}
            }
            RecoveryAction::RollbackAndRetryTool {
                rollback_tokens,
                retry_temperature: self.config.retry_temperature,
            }
        } else {
            self.tool_tokens_buffered = 0;
            self.tool_nudges_used = 0;
            self.state = ParserState::Normal;
            events.push(ParseEvent::ToolCallAborted {
                had_prior_output: self.had_prior_output,
            });
            RecoveryAction::AbortToolCall {
                had_prior_output: self.had_prior_output,
            }
        }
    }

    fn push_text_internal(&mut self, text: &str, events: &mut Vec<ParseEvent>) -> RecoveryAction {
        if !text.is_empty() {
            match &mut self.state {
                ParserState::Normal | ParserState::Thinking { .. } => {
                    self.pending.push_str(text);
                }
                ParserState::BufferingTaggedTool { buf } => {
                    buf.push_str(text);
                }
                ParserState::BufferingMistralTool { buf, .. } => {
                    buf.push_str(text);
                }
            }
        }

        loop {
            match &self.state {
                ParserState::Normal => {
                    let tags = self.config.dialect.tags();
                    let can_think = self.can_open_think_now();
                    let mut candidates: Vec<(&'static str, OpenKind)> = Vec::with_capacity(3);
                    if can_think {
                        candidates.push((tags.think_open, OpenKind::Think(tags.think_close)));
                        if let (Some(alt_o), Some(alt_c)) =
                            (tags.alt_think_open, tags.alt_think_close)
                        {
                            candidates.push((alt_o, OpenKind::Think(alt_c)));
                        }
                    }
                    if !self.config.tools.is_empty() || self.config.stop_on_tool_prefix {
                        candidates.push((tags.tool_call_open, OpenKind::Tool));
                    }

                    let mut best: Option<(usize, usize, OpenKind)> = None;
                    for &(tag, kind) in &candidates {
                        if let Some(pos) = self.pending.find(tag) {
                            if matches!(kind, OpenKind::Think(_))
                                && !self.pending[..pos].trim().is_empty()
                            {
                                continue;
                            }
                            if best.is_none_or(|(bpos, _, _)| pos < bpos) {
                                best = Some((pos, tag.len(), kind));
                            }
                        }
                    }

                    if let Some((pos, tag_len, kind)) = best {
                        if pos > 0 {
                            let prefix = self.pending[..pos].to_string();
                            if !prefix.trim().is_empty() {
                                self.saw_turn_content = true;
                            }
                            self.had_prior_output = true;
                            events.push(ParseEvent::TextDelta(prefix));
                        }
                        let rest = self.pending[pos + tag_len..].to_string();
                        self.pending.clear();
                        match kind {
                            OpenKind::Think(close_tag) => {
                                self.state = ParserState::Thinking { close_tag };
                                self.pending = rest;
                            }
                            OpenKind::Tool => {
                                self.saw_turn_content = true;
                                if self.config.tools.is_empty() && self.config.stop_on_tool_prefix {
                                    return RecoveryAction::StopSequence;
                                }
                                self.tool_tokens_buffered = 0;
                                self.tool_nudges_used = 0;
                                self.tool_retries_used = 0;
                                if tags.tool_call_close.is_some() {
                                    self.state = ParserState::BufferingTaggedTool { buf: rest };
                                } else {
                                    self.state = ParserState::BufferingMistralTool {
                                        buf: rest,
                                        mode: MistralToolMode::Detecting,
                                        array_emitted_any: false,
                                    };
                                }
                            }
                        }
                        continue;
                    }

                    let mut hold_tags: Vec<&str> = Vec::with_capacity(candidates.len());
                    for &(tag, kind) in &candidates {
                        if matches!(kind, OpenKind::Think(_)) {
                            let trimmed = self.pending.trim_start();
                            if !trimmed.is_empty() && tag.starts_with(trimmed) {
                                hold_tags.push(tag);
                            }
                        } else {
                            hold_tags.push(tag);
                        }
                    }
                    let hold = partial_suffix_match(&self.pending, &hold_tags);
                    let emit_len = self.pending.len() - hold;
                    if emit_len > 0 {
                        let out: String = self.pending.drain(..emit_len).collect();
                        if !out.trim().is_empty() {
                            self.saw_turn_content = true;
                        }
                        self.had_prior_output = true;
                        events.push(ParseEvent::TextDelta(out));
                    }
                    return RecoveryAction::None;
                }
                ParserState::Thinking { close_tag } => {
                    let close_tag = *close_tag;
                    if let Some(pos) = self.pending.find(close_tag) {
                        if pos > 0 {
                            let think_part = self.pending[..pos].to_string();
                            events.push(ParseEvent::ThinkingDelta(think_part));
                        }
                        let rest = self.pending[pos + close_tag.len()..].to_string();
                        self.pending = rest;
                        self.state = ParserState::Normal;
                        self.saw_turn_content = true;
                        continue;
                    }
                    let hold = partial_suffix_match(&self.pending, &[close_tag]);
                    let emit_len = self.pending.len() - hold;
                    if emit_len > 0 {
                        let out: String = self.pending.drain(..emit_len).collect();
                        events.push(ParseEvent::ThinkingDelta(out));
                    }
                    return RecoveryAction::None;
                }
                ParserState::BufferingTaggedTool { .. } => {
                    let close_tag = self
                        .config
                        .dialect
                        .tags()
                        .tool_call_close
                        .unwrap_or("</tool_call>");
                    let found = match &self.state {
                        ParserState::BufferingTaggedTool { buf } => {
                            find_tag_outside_json_string(buf, close_tag)
                        }
                        _ => None,
                    };
                    let Some(pos) = found else {
                        return RecoveryAction::None;
                    };
                    let (payload, rest) = match &mut self.state {
                        ParserState::BufferingTaggedTool { buf } => {
                            let p = buf[..pos].trim().to_string();
                            let r = buf[pos + close_tag.len()..].to_string();
                            (p, r)
                        }
                        _ => unreachable!(),
                    };

                    match self.parse_and_validate_json_tool(&payload) {
                        Ok(call) => {
                            self.had_prior_output = true;
                            self.saw_turn_content = true;
                            self.tool_tokens_buffered = 0;
                            self.tool_nudges_used = 0;
                            self.tool_retries_used = 0;
                            events.push(ParseEvent::ToolCallComplete(call));
                            self.state = ParserState::Normal;
                            self.pending = rest;
                            continue;
                        }
                        Err(_) => {
                            return self.escalate_tool_failure(events);
                        }
                    }
                }
                ParserState::BufferingMistralTool { .. } => {
                    let step = self.step_mistral_tool(events);
                    match step {
                        MistralStep::NeedMore => return RecoveryAction::None,
                        MistralStep::Continue => continue,
                        MistralStep::Recovery(act) => return act,
                    }
                }
            }
        }
    }

    fn step_mistral_tool(&mut self, events: &mut Vec<ParseEvent>) -> MistralStep {
        let (buf_snapshot, mode) = match &self.state {
            ParserState::BufferingMistralTool { buf, mode, .. } => (buf.clone(), *mode),
            _ => return MistralStep::NeedMore,
        };

        let trimmed_start = buf_snapshot.trim_start();
        let leading_ws = buf_snapshot.len() - trimmed_start.len();

        match mode {
            MistralToolMode::Detecting => {
                if trimmed_start.is_empty() {
                    return MistralStep::NeedMore;
                }
                if trimmed_start.starts_with('[') {
                    if let ParserState::BufferingMistralTool { buf, mode, .. } = &mut self.state {
                        buf.drain(..leading_ws + 1);
                        *mode = MistralToolMode::JsonArray;
                    }
                    return MistralStep::Continue;
                }
                if trimmed_start.starts_with('{') {
                    if let ParserState::BufferingMistralTool { buf, mode, .. } = &mut self.state {
                        buf.drain(..leading_ws);
                        *mode = MistralToolMode::JsonObject;
                    }
                    return MistralStep::Continue;
                }
                if let ParserState::BufferingMistralTool { buf, mode, .. } = &mut self.state {
                    buf.drain(..leading_ws);
                    *mode = MistralToolMode::ArgsSyntax;
                }
                MistralStep::Continue
            }
            MistralToolMode::JsonArray => {
                let mut skip = leading_ws;
                let bytes = buf_snapshot.as_bytes();
                while skip < bytes.len()
                    && (bytes[skip].is_ascii_whitespace() || bytes[skip] == b',')
                {
                    skip += 1;
                }
                if skip >= bytes.len() {
                    return MistralStep::NeedMore;
                }
                if bytes[skip] == b']' {
                    let rest = buf_snapshot[skip + 1..].to_string();
                    self.tool_tokens_buffered = 0;
                    self.tool_nudges_used = 0;
                    self.tool_retries_used = 0;
                    self.state = ParserState::Normal;
                    self.pending = rest;
                    return MistralStep::Continue;
                }
                if bytes[skip] != b'{' {
                    return MistralStep::Recovery(self.escalate_tool_failure(events));
                }
                let slice = &buf_snapshot[skip..];
                let Some(obj_end) = find_balanced_json_object_end(slice) else {
                    return MistralStep::NeedMore;
                };
                let obj_str = &slice[..obj_end];
                match self.parse_and_validate_json_tool(obj_str) {
                    Ok(call) => {
                        self.had_prior_output = true;
                        self.saw_turn_content = true;
                        self.tool_tokens_buffered = 0;
                        self.tool_nudges_used = 0;
                        self.tool_retries_used = 0;
                        events.push(ParseEvent::ToolCallComplete(call));
                        if let ParserState::BufferingMistralTool {
                            buf,
                            array_emitted_any,
                            ..
                        } = &mut self.state
                        {
                            buf.drain(..skip + obj_end);
                            *array_emitted_any = true;
                        }
                        MistralStep::Continue
                    }
                    Err(_) => MistralStep::Recovery(self.escalate_tool_failure(events)),
                }
            }
            MistralToolMode::JsonObject => {
                let Some(obj_end) = find_balanced_json_object_end(trimmed_start) else {
                    return MistralStep::NeedMore;
                };
                let obj_str = &trimmed_start[..obj_end];
                let rest = trimmed_start[obj_end..].to_string();
                match self.parse_and_validate_json_tool(obj_str) {
                    Ok(call) => {
                        self.had_prior_output = true;
                        self.saw_turn_content = true;
                        self.tool_tokens_buffered = 0;
                        self.tool_nudges_used = 0;
                        self.tool_retries_used = 0;
                        events.push(ParseEvent::ToolCallComplete(call));
                        self.state = ParserState::Normal;
                        self.pending = rest;
                        MistralStep::Continue
                    }
                    Err(_) => MistralStep::Recovery(self.escalate_tool_failure(events)),
                }
            }
            MistralToolMode::ArgsSyntax => {
                let sep = self
                    .config
                    .dialect
                    .tags()
                    .tool_args_separator
                    .unwrap_or("[ARGS]");
                let Some(sep_pos) = buf_snapshot.find(sep) else {
                    return MistralStep::NeedMore;
                };
                let name = buf_snapshot[..sep_pos].trim().to_string();
                let after = buf_snapshot[sep_pos + sep.len()..].trim_start();
                if after.is_empty() {
                    return MistralStep::NeedMore;
                }
                if !after.starts_with('{') {
                    return MistralStep::Recovery(self.escalate_tool_failure(events));
                }
                let Some(obj_end) = find_balanced_json_object_end(after) else {
                    return MistralStep::NeedMore;
                };
                let args_str = &after[..obj_end];
                let rest = after[obj_end..].to_string();
                match self.validate_named_tool(&name, args_str) {
                    Ok(call) => {
                        self.had_prior_output = true;
                        self.saw_turn_content = true;
                        self.tool_tokens_buffered = 0;
                        self.tool_nudges_used = 0;
                        self.tool_retries_used = 0;
                        events.push(ParseEvent::ToolCallComplete(call));
                        self.state = ParserState::Normal;
                        self.pending = rest;
                        MistralStep::Continue
                    }
                    Err(_) => MistralStep::Recovery(self.escalate_tool_failure(events)),
                }
            }
        }
    }

    fn parse_and_validate_json_tool(&mut self, payload: &str) -> Result<ParsedToolCall, String> {
        let trimmed = payload.trim();
        if let Some(rest_fn) = trimmed.strip_prefix("<function=") {
            return self.parse_and_validate_xml_function_tool(rest_fn);
        }
        let value: Value =
            serde_json::from_str(trimmed).map_err(|_| "invalid tool call json".to_string())?;
        let obj = value
            .as_object()
            .ok_or_else(|| "tool call must be a json object".to_string())?;
        let name = obj
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| "tool call missing name".to_string())?;
        let raw_args = obj
            .get("arguments")
            .cloned()
            .unwrap_or_else(|| Value::Object(serde_json::Map::new()));
        let arguments = match raw_args {
            Value::String(s) => serde_json::from_str::<Value>(&s)
                .map_err(|_| "invalid tool arguments".to_string())?,
            other => other,
        };
        let explicit_id = obj.get("id").and_then(Value::as_str).map(ToOwned::to_owned);
        self.finalize_tool_call(name, arguments, explicit_id)
    }

    fn parse_and_validate_xml_function_tool(
        &mut self,
        rest_fn: &str,
    ) -> Result<ParsedToolCall, String> {
        let Some((raw_name, after_name)) = rest_fn.split_once('>') else {
            return Err("unclosed <function=...> tag".to_string());
        };
        let name = raw_name.trim().to_string();
        let body = after_name
            .trim()
            .strip_suffix("</function>")
            .unwrap_or(after_name.trim());
        let mut map = serde_json::Map::new();
        let mut cursor = body.trim();
        while !cursor.is_empty() {
            let Some(after_open) = cursor.strip_prefix("<parameter=") else {
                return Err("expected <parameter=...> inside <function>".to_string());
            };
            let Some((raw_key, after_key)) = after_open.split_once('>') else {
                return Err("unclosed <parameter=...> tag".to_string());
            };
            let Some((raw_val, after_close)) = after_key.split_once("</parameter>") else {
                return Err("missing </parameter> tag".to_string());
            };
            let key = raw_key.trim().to_string();
            let val_trimmed = raw_val
                .strip_prefix('\n')
                .unwrap_or(raw_val)
                .strip_suffix('\n')
                .unwrap_or_else(|| raw_val.strip_prefix('\n').unwrap_or(raw_val));
            let expected_type = self
                .config
                .tools
                .iter()
                .find(|t| t.name == name)
                .and_then(|t| t.parameters.get("properties"))
                .and_then(|p| p.get(&key))
                .and_then(|s| s.get("type"))
                .and_then(Value::as_str);
            let parsed_val = if expected_type == Some("string") {
                Value::String(val_trimmed.to_string())
            } else if let Ok(v) = serde_json::from_str::<Value>(val_trimmed.trim()) {
                v
            } else {
                Value::String(val_trimmed.to_string())
            };
            map.insert(key, parsed_val);
            cursor = after_close.trim();
        }
        self.finalize_tool_call(&name, Value::Object(map), None)
    }

    fn validate_named_tool(
        &mut self,
        name: &str,
        args_json: &str,
    ) -> Result<ParsedToolCall, String> {
        let arguments: Value = serde_json::from_str(args_json)
            .map_err(|_| "invalid tool arguments json".to_string())?;
        self.finalize_tool_call(name, arguments, None)
    }

    fn finalize_tool_call(
        &mut self,
        name: &str,
        arguments: Value,
        explicit_id: Option<String>,
    ) -> Result<ParsedToolCall, String> {
        if name.is_empty() {
            return Err("empty tool name".to_string());
        }
        if !self.config.tools.is_empty() {
            let def = self
                .config
                .tools
                .iter()
                .find(|t| t.name == name)
                .ok_or_else(|| "unknown tool name".to_string())?;
            validate_json_schema(&arguments, &def.parameters).map_err(|e| e.to_string())?;
        }
        let index = self.next_tool_index;
        self.next_tool_index += 1;
        let id = explicit_id.unwrap_or_else(|| format!("{}{}", self.config.tool_id_prefix, index));
        Ok(ParsedToolCall {
            index,
            id,
            name: name.to_string(),
            arguments,
        })
    }
}

fn generation_prompt_suffix(dialect: ChatDialect, rendered_prompt: &str) -> Option<&str> {
    match dialect {
        ChatDialect::MuseGlimmer => None,
        ChatDialect::Qwen => {
            let header = "<|im_start|>assistant";
            let pos = rendered_prompt.rfind(header)?;
            let suffix = &rendered_prompt[pos + header.len()..];
            if suffix.contains("<|im_end|>") {
                return None;
            }
            Some(suffix)
        }
        ChatDialect::Llama => {
            let header = "<|start_header_id|>assistant<|end_header_id|>";
            let pos = rendered_prompt.rfind(header)?;
            let suffix = &rendered_prompt[pos + header.len()..];
            if suffix.contains("<|eot_id|>") {
                return None;
            }
            Some(suffix)
        }
        ChatDialect::MistralTekken => {
            let delimiters = ["[/INST]", "[/TOOL_RESULTS]", "</s>"];
            let mut best_end: Option<usize> = None;
            for delim in delimiters {
                if let Some(pos) = rendered_prompt.rfind(delim) {
                    let end = pos + delim.len();
                    if best_end.is_none_or(|b| end > b) {
                        best_end = Some(end);
                    }
                }
            }
            best_end.map(|end| &rendered_prompt[end..])
        }
    }
}

pub fn unclosed_think_close_tag(
    dialect: ChatDialect,
    rendered_prompt: &str,
) -> Option<&'static str> {
    let suffix = generation_prompt_suffix(dialect, rendered_prompt)?;
    let tags = dialect.tags();
    let pairs: [Option<(&'static str, &'static str)>; 2] = [
        Some((tags.think_open, tags.think_close)),
        tags.alt_think_open.zip(tags.alt_think_close),
    ];
    let mut best_open: Option<(usize, &'static str)> = None;
    let mut best_close: Option<usize> = None;
    for (open, close) in pairs.into_iter().flatten() {
        if let Some(pos) = suffix.rfind(open)
            && best_open.is_none_or(|(bpos, _)| pos > bpos)
        {
            best_open = Some((pos, close));
        }
        if let Some(pos) = suffix.rfind(close)
            && best_close.is_none_or(|bpos| pos > bpos)
        {
            best_close = Some(pos);
        }
    }
    match (best_open, best_close) {
        (Some((opos, close_tag)), Some(cpos)) if opos > cpos => Some(close_tag),
        (Some((_, close_tag)), None) => Some(close_tag),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy)]
enum OpenKind {
    Think(&'static str),
    Tool,
}

enum MistralStep {
    NeedMore,
    Continue,
    Recovery(RecoveryAction),
}

fn partial_suffix_match(text: &str, tags: &[&str]) -> usize {
    let mut longest = 0usize;
    for &tag in tags {
        let max_len = text.len().min(tag.len().saturating_sub(1));
        for len in (1..=max_len).rev() {
            if len <= longest {
                break;
            }
            let start = text.len() - len;
            if text.is_char_boundary(start) && text[start..] == tag[..len] {
                longest = len;
                break;
            }
        }
    }
    longest
}

fn find_tag_outside_json_string(s: &str, close_tag: &str) -> Option<usize> {
    if close_tag.is_empty() {
        return None;
    }
    let trimmed = s.trim_start();
    if trimmed.starts_with("<function=") {
        let leading = s.len() - trimmed.len();
        if let Some(fn_end) = trimmed.rfind("</function>") {
            let after_fn = leading + fn_end + "</function>".len();
            if let Some(rel) = s[after_fn..].find(close_tag) {
                return Some(after_fn + rel);
            }
        }
        return s.find(close_tag);
    }

    let bytes = s.as_bytes();
    let tag_bytes = close_tag.as_bytes();
    let mut in_string = false;
    let mut escape = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_string {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_string = true;
            i += 1;
            continue;
        }
        if i + tag_bytes.len() <= bytes.len() && &bytes[i..i + tag_bytes.len()] == tag_bytes {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn find_balanced_json_object_end(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    if bytes.first() != Some(&b'{') {
        return None;
    }
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escape = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_string {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }
        match b {
            b'"' => in_string = true,
            b'{' => depth += 1,
            b'}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(i + 1);
                }
            }
            _ => {}
        }
    }
    None
}
