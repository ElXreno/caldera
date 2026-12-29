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
struct ActiveStreamedTool {
    index: usize,
    id: String,
    args_sent: usize,
}

#[derive(Debug, Clone)]
struct XmlStringParamState {
    strip_leading_nl: bool,
    pending_nl: bool,
}

#[derive(Debug, Clone)]
struct ActiveXmlToolStream {
    index: usize,
    id: String,
    name: String,
    cursor: usize,
    emitted_any_param: bool,
    open_string_param: Option<XmlStringParamState>,
    closed_json: bool,
}

#[derive(Debug, Clone)]
struct ActiveDsmlParam {
    name: String,
    is_string: bool,
    raw_buf: String,
}

#[derive(Debug, Clone)]
struct ActiveDsmlInvoke {
    index: usize,
    id: String,
    name: String,
    args: serde_json::Map<String, Value>,
    emitted_any_param: bool,
    streamed_start: bool,
    active_param: Option<ActiveDsmlParam>,
}

#[derive(Debug, Clone)]
struct DsmlStreamState {
    buf: String,
    emitted_any_call: bool,
    current_invoke: Option<ActiveDsmlInvoke>,
}

#[derive(Debug, Clone)]
enum ParserState {
    Normal,
    Thinking {
        close_tag: &'static str,
    },
    BufferingTaggedTool {
        buf: String,
        streamed: Option<ActiveStreamedTool>,
        xml_stream: Option<ActiveXmlToolStream>,
    },
    BufferingMistralTool {
        buf: String,
        mode: MistralToolMode,
        array_emitted_any: bool,
        streamed: Option<ActiveStreamedTool>,
    },
    BufferingDsmlTool(DsmlStreamState),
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
            ParserState::BufferingTaggedTool { .. }
                | ParserState::BufferingMistralTool { .. }
                | ParserState::BufferingDsmlTool(_)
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
                ParserState::BufferingTaggedTool { buf, .. } => !buf.is_empty(),
                ParserState::BufferingMistralTool { buf, .. } => !buf.is_empty(),
                ParserState::BufferingDsmlTool(ds) => !ds.buf.is_empty(),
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
            ParserState::BufferingTaggedTool {
                buf,
                streamed,
                xml_stream,
            } => {
                buf.clear();
                *streamed = None;
                *xml_stream = None;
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
                streamed,
            } => {
                let trimmed = buf.trim();
                let clean_array_end = *mode == MistralToolMode::JsonArray
                    && *array_emitted_any
                    && streamed.is_none()
                    && trimmed == "]";
                buf.clear();
                *streamed = None;
                self.tool_tokens_buffered = 0;
                self.state = ParserState::Normal;
                if !clean_array_end {
                    events.push(ParseEvent::ToolCallAborted {
                        had_prior_output: self.had_prior_output,
                    });
                }
            }
            ParserState::BufferingDsmlTool(ds) => {
                let clean =
                    ds.emitted_any_call && ds.current_invoke.is_none() && ds.buf.trim().is_empty();
                ds.buf.clear();
                ds.current_invoke = None;
                self.tool_tokens_buffered = 0;
                self.state = ParserState::Normal;
                if !clean {
                    events.push(ParseEvent::ToolCallAborted {
                        had_prior_output: self.had_prior_output,
                    });
                }
            }
        }
        events
    }

    fn active_tool_already_streamed(&self) -> bool {
        match &self.state {
            ParserState::BufferingTaggedTool {
                streamed,
                xml_stream,
                ..
            } => streamed.is_some() || xml_stream.is_some(),
            ParserState::BufferingMistralTool { streamed, .. } => streamed.is_some(),
            ParserState::BufferingDsmlTool(ds) => {
                ds.emitted_any_call
                    || ds
                        .current_invoke
                        .as_ref()
                        .is_some_and(|inv| inv.streamed_start)
            }
            _ => false,
        }
    }

    fn escalate_tool_failure(&mut self, events: &mut Vec<ParseEvent>) -> RecoveryAction {
        if !self.active_tool_already_streamed()
            && self.tool_retries_used < self.config.max_tool_retries
        {
            let rollback_tokens = self.tool_tokens_buffered;
            self.tool_retries_used += 1;
            self.tool_nudges_used = 0;
            self.tool_tokens_buffered = 0;
            self.loop_breaker.reset();
            match &mut self.state {
                ParserState::BufferingTaggedTool {
                    buf,
                    streamed,
                    xml_stream,
                } => {
                    buf.clear();
                    *streamed = None;
                    *xml_stream = None;
                }
                ParserState::BufferingMistralTool {
                    buf,
                    mode,
                    array_emitted_any,
                    streamed,
                } => {
                    buf.clear();
                    *mode = MistralToolMode::Detecting;
                    *array_emitted_any = false;
                    *streamed = None;
                }
                ParserState::BufferingDsmlTool(ds) => {
                    ds.buf.clear();
                    ds.emitted_any_call = false;
                    ds.current_invoke = None;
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
                ParserState::BufferingTaggedTool { buf, .. } => {
                    buf.push_str(text);
                }
                ParserState::BufferingMistralTool { buf, .. } => {
                    buf.push_str(text);
                }
                ParserState::BufferingDsmlTool(ds) => {
                    ds.buf.push_str(text);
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
                                if self.config.dialect == ChatDialect::DeepSeekV41 {
                                    self.state = ParserState::BufferingDsmlTool(DsmlStreamState {
                                        buf: rest,
                                        emitted_any_call: false,
                                        current_invoke: None,
                                    });
                                } else if tags.tool_call_close.is_some() {
                                    self.state = ParserState::BufferingTaggedTool {
                                        buf: rest,
                                        streamed: None,
                                        xml_stream: None,
                                    };
                                } else {
                                    self.state = ParserState::BufferingMistralTool {
                                        buf: rest,
                                        mode: MistralToolMode::Detecting,
                                        array_emitted_any: false,
                                        streamed: None,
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
                        ParserState::BufferingTaggedTool { buf, .. } => {
                            find_tag_outside_json_string(buf, close_tag)
                        }
                        _ => None,
                    };
                    if self.config.stream_tools {
                        self.stream_tagged_tool_progress(found, events);
                    }
                    let Some(pos) = found else {
                        return RecoveryAction::None;
                    };
                    let (payload, rest, reserved) = match &mut self.state {
                        ParserState::BufferingTaggedTool {
                            buf,
                            streamed,
                            xml_stream,
                        } => {
                            let p = buf[..pos].trim().to_string();
                            let r = buf[pos + close_tag.len()..].to_string();
                            let res = streamed
                                .take()
                                .map(|s| (s.index, s.id))
                                .or_else(|| xml_stream.take().map(|x| (x.index, x.id)));
                            (p, r, res)
                        }
                        _ => unreachable!(),
                    };

                    let was_streamed = reserved.is_some();
                    match self.parse_and_validate_json_tool_with_reserved(&payload, reserved) {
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
                            if was_streamed {
                                self.tool_tokens_buffered = 0;
                                self.tool_nudges_used = 0;
                                self.state = ParserState::Normal;
                                events.push(ParseEvent::ToolCallAborted {
                                    had_prior_output: self.had_prior_output,
                                });
                                return RecoveryAction::AbortToolCall {
                                    had_prior_output: self.had_prior_output,
                                };
                            }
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
                ParserState::BufferingDsmlTool(_) => {
                    let step = self.step_dsml_tool(events);
                    match step {
                        MistralStep::NeedMore => return RecoveryAction::None,
                        MistralStep::Continue => continue,
                        MistralStep::Recovery(act) => return act,
                    }
                }
            }
        }
    }

    fn is_allowed_tool_name(&self, name: &str) -> bool {
        if name.is_empty() {
            return false;
        }
        self.config.tools.is_empty() || self.config.tools.iter().any(|t| t.name == name)
    }

    fn reserve_streamed_tool(
        &mut self,
        name: &str,
        explicit_id: Option<String>,
        events: &mut Vec<ParseEvent>,
    ) -> ActiveStreamedTool {
        let index = self.next_tool_index;
        self.next_tool_index += 1;
        let id = explicit_id.unwrap_or_else(|| format!("{}{}", self.config.tool_id_prefix, index));
        self.had_prior_output = true;
        self.saw_turn_content = true;
        events.push(ParseEvent::ToolCallStart {
            index,
            id: id.clone(),
            name: name.to_string(),
        });
        ActiveStreamedTool {
            index,
            id,
            args_sent: 0,
        }
    }

    fn emit_streamed_json_args_delta(
        &mut self,
        name: &str,
        explicit_id: Option<String>,
        args_slice: &str,
        events: &mut Vec<ParseEvent>,
        slot: &mut Option<ActiveStreamedTool>,
    ) {
        if !self.config.stream_tools || !args_slice.starts_with('{') {
            return;
        }
        if slot.is_none() {
            if !self.is_allowed_tool_name(name) {
                return;
            }
            *slot = Some(self.reserve_streamed_tool(name, explicit_id, events));
        }
        let Some(active) = slot.as_mut() else {
            return;
        };
        let end = find_balanced_json_object_end(args_slice).unwrap_or(args_slice.len());
        if end > active.args_sent && args_slice.is_char_boundary(active.args_sent) {
            let delta = args_slice[active.args_sent..end].to_string();
            active.args_sent = end;
            if !delta.is_empty() {
                events.push(ParseEvent::ToolCallArgsDelta {
                    index: active.index,
                    id: active.id.clone(),
                    delta,
                });
            }
        }
    }

    fn stream_tagged_tool_progress(
        &mut self,
        close_pos: Option<usize>,
        events: &mut Vec<ParseEvent>,
    ) {
        let (buf_slice, has_streamed, has_xml) = match &self.state {
            ParserState::BufferingTaggedTool {
                buf,
                streamed,
                xml_stream,
            } => {
                let end = close_pos.unwrap_or(buf.len());
                (
                    buf[..end].to_string(),
                    streamed.is_some(),
                    xml_stream.is_some(),
                )
            }
            _ => return,
        };
        let trimmed = buf_slice.trim_start();
        let leading = buf_slice.len() - trimmed.len();
        if has_xml || (!has_streamed && trimmed.starts_with("<function=")) {
            self.stream_xml_tool_progress(&buf_slice, leading, close_pos.is_some(), events);
            return;
        }
        if trimmed.starts_with('{')
            && let Some((name, explicit_id, args_rel)) = find_json_tool_args_prefix(trimmed)
        {
            let args_slice = &trimmed[args_rel..];
            let mut slot = match &mut self.state {
                ParserState::BufferingTaggedTool { streamed, .. } => streamed.take(),
                _ => None,
            };
            self.emit_streamed_json_args_delta(&name, explicit_id, args_slice, events, &mut slot);
            if let ParserState::BufferingTaggedTool { streamed, .. } = &mut self.state {
                *streamed = slot;
            }
        }
    }

    fn stream_xml_tool_progress(
        &mut self,
        buf_slice: &str,
        leading: usize,
        closing: bool,
        events: &mut Vec<ParseEvent>,
    ) {
        let mut xml = match &mut self.state {
            ParserState::BufferingTaggedTool { xml_stream, .. } => xml_stream.take(),
            _ => None,
        };
        if xml.is_none() {
            let trimmed = &buf_slice[leading..];
            let Some(rest_fn) = trimmed.strip_prefix("<function=") else {
                return;
            };
            let Some(gt) = rest_fn.find('>') else {
                return;
            };
            let name = rest_fn[..gt].trim();
            if !self.is_allowed_tool_name(name) {
                return;
            }
            let active = self.reserve_streamed_tool(name, None, events);
            events.push(ParseEvent::ToolCallArgsDelta {
                index: active.index,
                id: active.id.clone(),
                delta: "{".to_string(),
            });
            let cursor = leading + "<function=".len() + gt + 1;
            xml = Some(ActiveXmlToolStream {
                index: active.index,
                id: active.id,
                name: name.to_string(),
                cursor,
                emitted_any_param: false,
                open_string_param: None,
                closed_json: false,
            });
        }
        let Some(ref mut x) = xml else {
            return;
        };
        while !x.closed_json {
            if let Some(ref mut sp) = x.open_string_param {
                let tail = &buf_slice[x.cursor..];
                if sp.strip_leading_nl {
                    if tail.is_empty() {
                        break;
                    }
                    if tail.starts_with('\n') {
                        x.cursor += 1;
                        sp.strip_leading_nl = false;
                        continue;
                    }
                    sp.strip_leading_nl = false;
                }
                if let Some(end_pos) = tail.find("</parameter>") {
                    let chunk = &tail[..end_pos];
                    let mut raw = String::new();
                    if let Some(stripped) = chunk.strip_suffix('\n') {
                        if sp.pending_nl {
                            raw.push('\n');
                        }
                        raw.push_str(stripped);
                    } else if !chunk.is_empty() {
                        if sp.pending_nl {
                            raw.push('\n');
                        }
                        raw.push_str(chunk);
                    }
                    let mut delta = json_escape_string_inner(&raw);
                    delta.push('"');
                    events.push(ParseEvent::ToolCallArgsDelta {
                        index: x.index,
                        id: x.id.clone(),
                        delta,
                    });
                    x.cursor += end_pos + "</parameter>".len();
                    x.open_string_param = None;
                    continue;
                }
                let hold = partial_suffix_match(tail, &["</parameter>"]);
                let safe_len = tail.len() - hold;
                if safe_len == 0 {
                    break;
                }
                let chunk = &tail[..safe_len];
                let mut raw = String::new();
                if let Some(stripped) = chunk.strip_suffix('\n') {
                    if sp.pending_nl {
                        raw.push('\n');
                    }
                    raw.push_str(stripped);
                    sp.pending_nl = true;
                } else {
                    if sp.pending_nl {
                        raw.push('\n');
                    }
                    raw.push_str(chunk);
                    sp.pending_nl = false;
                }
                x.cursor += safe_len;
                if !raw.is_empty() {
                    events.push(ParseEvent::ToolCallArgsDelta {
                        index: x.index,
                        id: x.id.clone(),
                        delta: json_escape_string_inner(&raw),
                    });
                }
                break;
            }

            let tail = &buf_slice[x.cursor..];
            let trimmed = tail.trim_start();
            x.cursor += tail.len() - trimmed.len();
            if trimmed.is_empty() {
                if closing {
                    events.push(ParseEvent::ToolCallArgsDelta {
                        index: x.index,
                        id: x.id.clone(),
                        delta: "}".to_string(),
                    });
                    x.closed_json = true;
                }
                break;
            }
            if trimmed.starts_with("</function>") {
                events.push(ParseEvent::ToolCallArgsDelta {
                    index: x.index,
                    id: x.id.clone(),
                    delta: "}".to_string(),
                });
                x.cursor += "</function>".len();
                x.closed_json = true;
                break;
            }
            let Some(after_open) = trimmed.strip_prefix("<parameter=") else {
                break;
            };
            let Some(gt) = after_open.find('>') else {
                break;
            };
            let key = after_open[..gt].trim();
            let tool_params = self
                .config
                .tools
                .iter()
                .find(|t| t.name == x.name)
                .map(|t| &t.parameters);
            let prop_schema =
                tool_params.and_then(|root| find_tool_property_schema(root, root, key, 0));
            let (is_text, is_null) = tool_params.map_or((false, false), |root| {
                xml_schema_text_kinds(root, prop_schema, 0)
            });
            let key_json = serde_json::to_string(key).unwrap_or_else(|_| "\"\"".to_string());
            if is_text && !is_null {
                let prefix = if x.emitted_any_param {
                    format!(",{key_json}:\"")
                } else {
                    format!("{key_json}:\"")
                };
                events.push(ParseEvent::ToolCallArgsDelta {
                    index: x.index,
                    id: x.id.clone(),
                    delta: prefix,
                });
                x.emitted_any_param = true;
                x.cursor += "<parameter=".len() + gt + 1;
                x.open_string_param = Some(XmlStringParamState {
                    strip_leading_nl: true,
                    pending_nl: false,
                });
                continue;
            }
            let after_gt = &after_open[gt + 1..];
            let Some(end_pos) = after_gt.find("</parameter>") else {
                break;
            };
            let raw_val = &after_gt[..end_pos];
            let val_trimmed = raw_val
                .strip_prefix('\n')
                .unwrap_or(raw_val)
                .strip_suffix('\n')
                .unwrap_or_else(|| raw_val.strip_prefix('\n').unwrap_or(raw_val));
            let parsed_val = decode_xml_param(val_trimmed, tool_params, prop_schema);
            let val_json =
                serde_json::to_string(&parsed_val).unwrap_or_else(|_| "null".to_string());
            let delta = if x.emitted_any_param {
                format!(",{key_json}:{val_json}")
            } else {
                format!("{key_json}:{val_json}")
            };
            events.push(ParseEvent::ToolCallArgsDelta {
                index: x.index,
                id: x.id.clone(),
                delta,
            });
            x.emitted_any_param = true;
            x.cursor += "<parameter=".len() + gt + 1 + end_pos + "</parameter>".len();
        }
        if closing && !x.closed_json {
            if let Some(ref mut sp) = x.open_string_param {
                let tail = &buf_slice[x.cursor..];
                let mut raw = String::new();
                if sp.pending_nl {
                    raw.push('\n');
                }
                raw.push_str(tail);
                let mut delta = json_escape_string_inner(&raw);
                delta.push('"');
                events.push(ParseEvent::ToolCallArgsDelta {
                    index: x.index,
                    id: x.id.clone(),
                    delta,
                });
                x.cursor = buf_slice.len();
                x.open_string_param = None;
            }
            events.push(ParseEvent::ToolCallArgsDelta {
                index: x.index,
                id: x.id.clone(),
                delta: "}".to_string(),
            });
            x.closed_json = true;
        }
        if let ParserState::BufferingTaggedTool { xml_stream, .. } = &mut self.state {
            *xml_stream = xml;
        }
    }

    fn step_dsml_tool(&mut self, events: &mut Vec<ParseEvent>) -> MistralStep {
        const CALLS_CLOSE: &str = "</\u{ff5c}DSML\u{ff5c} calls>";
        const INVOKE_OPEN: &str = "<\u{ff5c}DSML\u{ff5c} invoke name=\"";
        const INVOKE_CLOSE: &str = "</\u{ff5c}DSML\u{ff5c} invoke>";
        const PARAM_OPEN: &str = "<\u{ff5c}DSML\u{ff5c} parameter name=\"";
        const PARAM_CLOSE: &str = "</\u{ff5c}DSML\u{ff5c} parameter>";

        let mut ds = match std::mem::replace(&mut self.state, ParserState::Normal) {
            ParserState::BufferingDsmlTool(state) => state,
            other => {
                self.state = other;
                return MistralStep::NeedMore;
            }
        };

        loop {
            if ds.current_invoke.is_none() {
                let trimmed_len = ds.buf.len() - ds.buf.trim_start().len();
                if trimmed_len > 0 {
                    ds.buf.drain(..trimmed_len);
                }
                if ds.buf.is_empty() {
                    self.state = ParserState::BufferingDsmlTool(ds);
                    return MistralStep::NeedMore;
                }
                if let Some(rest) = ds.buf.strip_prefix(CALLS_CLOSE) {
                    let rest = rest.to_string();
                    if !ds.emitted_any_call {
                        self.state = ParserState::BufferingDsmlTool(ds);
                        return MistralStep::Recovery(self.escalate_tool_failure(events));
                    }
                    self.tool_tokens_buffered = 0;
                    self.tool_nudges_used = 0;
                    self.tool_retries_used = 0;
                    self.state = ParserState::Normal;
                    self.pending = rest;
                    return MistralStep::Continue;
                }
                if let Some(after_open) = ds.buf.strip_prefix(INVOKE_OPEN) {
                    let Some(q_pos) = after_open.find('"') else {
                        if ds.buf.len() > 512 {
                            self.state = ParserState::BufferingDsmlTool(ds);
                            return MistralStep::Recovery(self.escalate_tool_failure(events));
                        }
                        self.state = ParserState::BufferingDsmlTool(ds);
                        return MistralStep::NeedMore;
                    };
                    let after_q = &after_open[q_pos + 1..];
                    let Some(gt_pos) = after_q.find('>') else {
                        if ds.buf.len() > 512 {
                            self.state = ParserState::BufferingDsmlTool(ds);
                            return MistralStep::Recovery(self.escalate_tool_failure(events));
                        }
                        self.state = ParserState::BufferingDsmlTool(ds);
                        return MistralStep::NeedMore;
                    };
                    let name = dsml_unescape_attr(&after_open[..q_pos]);
                    let consumed = INVOKE_OPEN.len() + q_pos + 1 + gt_pos + 1;
                    ds.buf.drain(..consumed);
                    if !self.is_allowed_tool_name(&name) {
                        self.state = ParserState::BufferingDsmlTool(ds);
                        return MistralStep::Recovery(self.escalate_tool_failure(events));
                    }
                    let (index, id, streamed_start) = if self.config.stream_tools {
                        let active = self.reserve_streamed_tool(&name, None, events);
                        events.push(ParseEvent::ToolCallArgsDelta {
                            index: active.index,
                            id: active.id.clone(),
                            delta: "{".to_string(),
                        });
                        (active.index, active.id, true)
                    } else {
                        (0, String::new(), false)
                    };
                    ds.current_invoke = Some(ActiveDsmlInvoke {
                        index,
                        id,
                        name,
                        args: serde_json::Map::new(),
                        emitted_any_param: false,
                        streamed_start,
                        active_param: None,
                    });
                    continue;
                }
                if CALLS_CLOSE.starts_with(ds.buf.as_str())
                    || INVOKE_OPEN.starts_with(ds.buf.as_str())
                {
                    self.state = ParserState::BufferingDsmlTool(ds);
                    return MistralStep::NeedMore;
                }
                self.state = ParserState::BufferingDsmlTool(ds);
                return MistralStep::Recovery(self.escalate_tool_failure(events));
            }

            let has_param = ds
                .current_invoke
                .as_ref()
                .is_some_and(|inv| inv.active_param.is_some());
            if has_param {
                if let Some(end_pos) = ds.buf.find(PARAM_CLOSE) {
                    let tail_raw = ds.buf[..end_pos].to_string();
                    ds.buf.drain(..end_pos + PARAM_CLOSE.len());
                    let inv = ds.current_invoke.as_mut().unwrap();
                    let mut param = inv.active_param.take().unwrap();
                    if param.is_string {
                        let tail_unescaped =
                            crate::profile::unescape_dsml_param_value(&tail_raw, PARAM_CLOSE);
                        if self.config.stream_tools && inv.streamed_start {
                            let mut delta = json_escape_string_inner(&tail_unescaped);
                            delta.push('"');
                            events.push(ParseEvent::ToolCallArgsDelta {
                                index: inv.index,
                                id: inv.id.clone(),
                                delta,
                            });
                        }
                        param.raw_buf.push_str(&tail_unescaped);
                        inv.args.insert(param.name, Value::String(param.raw_buf));
                    } else {
                        param.raw_buf.push_str(&tail_raw);
                        let unescaped =
                            crate::profile::unescape_dsml_param_value(&param.raw_buf, PARAM_CLOSE);
                        let parsed = serde_json::from_str::<Value>(unescaped.trim())
                            .unwrap_or_else(|_| Value::String(unescaped));
                        if self.config.stream_tools && inv.streamed_start {
                            let val_json = serde_json::to_string(&parsed)
                                .unwrap_or_else(|_| "null".to_string());
                            events.push(ParseEvent::ToolCallArgsDelta {
                                index: inv.index,
                                id: inv.id.clone(),
                                delta: val_json,
                            });
                        }
                        inv.args.insert(param.name, parsed);
                    }
                    continue;
                }

                let inv = ds.current_invoke.as_mut().unwrap();
                let param = inv.active_param.as_mut().unwrap();
                if param.is_string && self.config.stream_tools && inv.streamed_start {
                    let hold = dsml_param_stream_holdback(&ds.buf, PARAM_CLOSE);
                    let safe_len = ds.buf.len().saturating_sub(hold);
                    if safe_len > 0 && ds.buf.is_char_boundary(safe_len) {
                        let chunk: String = ds.buf.drain(..safe_len).collect();
                        let unescaped =
                            crate::profile::unescape_dsml_param_value(&chunk, PARAM_CLOSE);
                        if !unescaped.is_empty() {
                            events.push(ParseEvent::ToolCallArgsDelta {
                                index: inv.index,
                                id: inv.id.clone(),
                                delta: json_escape_string_inner(&unescaped),
                            });
                            param.raw_buf.push_str(&unescaped);
                        }
                    }
                }
                self.state = ParserState::BufferingDsmlTool(ds);
                return MistralStep::NeedMore;
            }

            let trimmed_len = ds.buf.len() - ds.buf.trim_start().len();
            if trimmed_len > 0 {
                ds.buf.drain(..trimmed_len);
            }
            if ds.buf.is_empty() {
                self.state = ParserState::BufferingDsmlTool(ds);
                return MistralStep::NeedMore;
            }
            if ds.buf.starts_with(INVOKE_CLOSE) {
                ds.buf.drain(..INVOKE_CLOSE.len());
                let inv = ds.current_invoke.take().unwrap();
                if self.config.stream_tools && inv.streamed_start {
                    events.push(ParseEvent::ToolCallArgsDelta {
                        index: inv.index,
                        id: inv.id.clone(),
                        delta: "}".to_string(),
                    });
                }
                let reserved = inv.streamed_start.then_some((inv.index, inv.id));
                match self.finalize_tool_call(&inv.name, Value::Object(inv.args), None, reserved) {
                    Ok(call) => {
                        self.had_prior_output = true;
                        self.saw_turn_content = true;
                        events.push(ParseEvent::ToolCallComplete(call));
                        ds.emitted_any_call = true;
                        continue;
                    }
                    Err(_) => {
                        if inv.streamed_start || ds.emitted_any_call {
                            self.tool_tokens_buffered = 0;
                            self.tool_nudges_used = 0;
                            self.state = ParserState::Normal;
                            events.push(ParseEvent::ToolCallAborted {
                                had_prior_output: self.had_prior_output,
                            });
                            return MistralStep::Recovery(RecoveryAction::AbortToolCall {
                                had_prior_output: self.had_prior_output,
                            });
                        }
                        self.state = ParserState::BufferingDsmlTool(ds);
                        return MistralStep::Recovery(self.escalate_tool_failure(events));
                    }
                }
            }
            if let Some(after_open) = ds.buf.strip_prefix(PARAM_OPEN) {
                let Some(q_pos) = after_open.find('"') else {
                    if ds.buf.len() > 512 {
                        self.state = ParserState::BufferingDsmlTool(ds);
                        return MistralStep::Recovery(self.escalate_tool_failure(events));
                    }
                    self.state = ParserState::BufferingDsmlTool(ds);
                    return MistralStep::NeedMore;
                };
                let after_q = &after_open[q_pos + 1..];
                let Some(gt_pos) = after_q.find('>') else {
                    if ds.buf.len() > 512 {
                        self.state = ParserState::BufferingDsmlTool(ds);
                        return MistralStep::Recovery(self.escalate_tool_failure(events));
                    }
                    self.state = ParserState::BufferingDsmlTool(ds);
                    return MistralStep::NeedMore;
                };
                let key = dsml_unescape_attr(&after_open[..q_pos]);
                let attrs = &after_q[..gt_pos];
                let inv_name = ds.current_invoke.as_ref().unwrap().name.clone();
                let is_string = if attrs.contains("string=\"true\"") {
                    true
                } else if attrs.contains("string=\"false\"") {
                    false
                } else {
                    let tool_params = self
                        .config
                        .tools
                        .iter()
                        .find(|t| t.name == inv_name)
                        .map(|t| &t.parameters);
                    let prop_schema =
                        tool_params.and_then(|root| find_tool_property_schema(root, root, &key, 0));
                    match prop_schema {
                        None => true,
                        Some(_) => {
                            let (is_text, _) =
                                xml_schema_text_kinds(tool_params.unwrap(), prop_schema, 0);
                            is_text
                        }
                    }
                };
                let consumed = PARAM_OPEN.len() + q_pos + 1 + gt_pos + 1;
                ds.buf.drain(..consumed);
                let inv = ds.current_invoke.as_mut().unwrap();
                if self.config.stream_tools && inv.streamed_start {
                    let key_json =
                        serde_json::to_string(&key).unwrap_or_else(|_| "\"\"".to_string());
                    let prefix = match (inv.emitted_any_param, is_string) {
                        (false, true) => format!("{key_json}:\""),
                        (true, true) => format!(",{key_json}:\""),
                        (false, false) => format!("{key_json}:"),
                        (true, false) => format!(",{key_json}:"),
                    };
                    events.push(ParseEvent::ToolCallArgsDelta {
                        index: inv.index,
                        id: inv.id.clone(),
                        delta: prefix,
                    });
                    inv.emitted_any_param = true;
                }
                inv.active_param = Some(ActiveDsmlParam {
                    name: key,
                    is_string,
                    raw_buf: String::new(),
                });
                continue;
            }
            if INVOKE_CLOSE.starts_with(ds.buf.as_str()) || PARAM_OPEN.starts_with(ds.buf.as_str())
            {
                self.state = ParserState::BufferingDsmlTool(ds);
                return MistralStep::NeedMore;
            }
            self.state = ParserState::BufferingDsmlTool(ds);
            return MistralStep::Recovery(self.escalate_tool_failure(events));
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
                if self.config.stream_tools
                    && let Some((name, explicit_id, args_rel)) = find_json_tool_args_prefix(slice)
                {
                    let mut slot = match &mut self.state {
                        ParserState::BufferingMistralTool { streamed, .. } => streamed.take(),
                        _ => None,
                    };
                    self.emit_streamed_json_args_delta(
                        &name,
                        explicit_id,
                        &slice[args_rel..],
                        events,
                        &mut slot,
                    );
                    if let ParserState::BufferingMistralTool { streamed, .. } = &mut self.state {
                        *streamed = slot;
                    }
                }
                let Some(obj_end) = find_balanced_json_object_end(slice) else {
                    return MistralStep::NeedMore;
                };
                let obj_str = &slice[..obj_end];
                let reserved = match &mut self.state {
                    ParserState::BufferingMistralTool { streamed, .. } => {
                        streamed.take().map(|s| (s.index, s.id))
                    }
                    _ => None,
                };
                let was_streamed = reserved.is_some();
                match self.parse_and_validate_json_tool_with_reserved(obj_str, reserved) {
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
                            streamed,
                            ..
                        } = &mut self.state
                        {
                            buf.drain(..skip + obj_end);
                            *array_emitted_any = true;
                            *streamed = None;
                        }
                        MistralStep::Continue
                    }
                    Err(_) => {
                        if was_streamed {
                            self.tool_tokens_buffered = 0;
                            self.tool_nudges_used = 0;
                            self.state = ParserState::Normal;
                            events.push(ParseEvent::ToolCallAborted {
                                had_prior_output: self.had_prior_output,
                            });
                            return MistralStep::Recovery(RecoveryAction::AbortToolCall {
                                had_prior_output: self.had_prior_output,
                            });
                        }
                        MistralStep::Recovery(self.escalate_tool_failure(events))
                    }
                }
            }
            MistralToolMode::JsonObject => {
                if self.config.stream_tools
                    && let Some((name, explicit_id, args_rel)) =
                        find_json_tool_args_prefix(trimmed_start)
                {
                    let mut slot = match &mut self.state {
                        ParserState::BufferingMistralTool { streamed, .. } => streamed.take(),
                        _ => None,
                    };
                    self.emit_streamed_json_args_delta(
                        &name,
                        explicit_id,
                        &trimmed_start[args_rel..],
                        events,
                        &mut slot,
                    );
                    if let ParserState::BufferingMistralTool { streamed, .. } = &mut self.state {
                        *streamed = slot;
                    }
                }
                let Some(obj_end) = find_balanced_json_object_end(trimmed_start) else {
                    return MistralStep::NeedMore;
                };
                let obj_str = &trimmed_start[..obj_end];
                let rest = trimmed_start[obj_end..].to_string();
                let reserved = match &mut self.state {
                    ParserState::BufferingMistralTool { streamed, .. } => {
                        streamed.take().map(|s| (s.index, s.id))
                    }
                    _ => None,
                };
                let was_streamed = reserved.is_some();
                match self.parse_and_validate_json_tool_with_reserved(obj_str, reserved) {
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
                    Err(_) => {
                        if was_streamed {
                            self.tool_tokens_buffered = 0;
                            self.tool_nudges_used = 0;
                            self.state = ParserState::Normal;
                            events.push(ParseEvent::ToolCallAborted {
                                had_prior_output: self.had_prior_output,
                            });
                            return MistralStep::Recovery(RecoveryAction::AbortToolCall {
                                had_prior_output: self.had_prior_output,
                            });
                        }
                        MistralStep::Recovery(self.escalate_tool_failure(events))
                    }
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
                if self.config.stream_tools {
                    let mut slot = match &mut self.state {
                        ParserState::BufferingMistralTool { streamed, .. } => streamed.take(),
                        _ => None,
                    };
                    self.emit_streamed_json_args_delta(&name, None, after, events, &mut slot);
                    if let ParserState::BufferingMistralTool { streamed, .. } = &mut self.state {
                        *streamed = slot;
                    }
                }
                let Some(obj_end) = find_balanced_json_object_end(after) else {
                    return MistralStep::NeedMore;
                };
                let args_str = &after[..obj_end];
                let rest = after[obj_end..].to_string();
                let reserved = match &mut self.state {
                    ParserState::BufferingMistralTool { streamed, .. } => {
                        streamed.take().map(|s| (s.index, s.id))
                    }
                    _ => None,
                };
                let was_streamed = reserved.is_some();
                match self.validate_named_tool_with_reserved(&name, args_str, reserved) {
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
                    Err(_) => {
                        if was_streamed {
                            self.tool_tokens_buffered = 0;
                            self.tool_nudges_used = 0;
                            self.state = ParserState::Normal;
                            events.push(ParseEvent::ToolCallAborted {
                                had_prior_output: self.had_prior_output,
                            });
                            return MistralStep::Recovery(RecoveryAction::AbortToolCall {
                                had_prior_output: self.had_prior_output,
                            });
                        }
                        MistralStep::Recovery(self.escalate_tool_failure(events))
                    }
                }
            }
        }
    }

    fn parse_and_validate_json_tool_with_reserved(
        &mut self,
        payload: &str,
        reserved: Option<(usize, String)>,
    ) -> Result<ParsedToolCall, String> {
        let trimmed = payload.trim();
        if let Some(rest_fn) = trimmed.strip_prefix("<function=") {
            return self.parse_and_validate_xml_function_tool(rest_fn, reserved);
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
        self.finalize_tool_call(name, arguments, explicit_id, reserved)
    }

    fn parse_and_validate_xml_function_tool(
        &mut self,
        rest_fn: &str,
        reserved: Option<(usize, String)>,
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
            let tool_params = self
                .config
                .tools
                .iter()
                .find(|t| t.name == name)
                .map(|t| &t.parameters);
            let prop_schema =
                tool_params.and_then(|root| find_tool_property_schema(root, root, &key, 0));
            let parsed_val = decode_xml_param(val_trimmed, tool_params, prop_schema);
            map.insert(key, parsed_val);
            cursor = after_close.trim();
        }
        self.finalize_tool_call(&name, Value::Object(map), None, reserved)
    }

    fn validate_named_tool_with_reserved(
        &mut self,
        name: &str,
        args_json: &str,
        reserved: Option<(usize, String)>,
    ) -> Result<ParsedToolCall, String> {
        let arguments: Value = serde_json::from_str(args_json)
            .map_err(|_| "invalid tool arguments json".to_string())?;
        self.finalize_tool_call(name, arguments, None, reserved)
    }

    fn finalize_tool_call(
        &mut self,
        name: &str,
        arguments: Value,
        explicit_id: Option<String>,
        reserved: Option<(usize, String)>,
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
        let (index, id) = if let Some((r_idx, r_id)) = reserved {
            (r_idx, r_id)
        } else {
            let index = self.next_tool_index;
            self.next_tool_index += 1;
            let id =
                explicit_id.unwrap_or_else(|| format!("{}{}", self.config.tool_id_prefix, index));
            (index, id)
        };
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
        ChatDialect::DeepSeekV41 => {
            let header = "<\u{ff5c}Assistant\u{ff5c}>";
            let pos = rendered_prompt.rfind(header)?;
            let suffix = &rendered_prompt[pos + header.len()..];
            if suffix.contains("<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>") {
                return None;
            }
            Some(suffix)
        }
    }
}

fn dsml_unescape_attr(s: &str) -> String {
    s.replace("&quot;", "\"")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&amp;", "&")
}

fn dsml_param_stream_holdback(tail: &str, param_close: &str) -> usize {
    let mut hold = partial_suffix_match(tail, &[param_close]);
    let close_tail = param_close.strip_prefix('<').unwrap_or(param_close);
    let lt_target = format!("lt;{close_tail}");
    if let Some(amp_pos) = tail.rfind('&') {
        let mut rest = &tail[amp_pos + 1..];
        while let Some(after) = rest.strip_prefix("amp;") {
            rest = after;
        }
        if rest.is_empty() || "amp;".starts_with(rest) || lt_target.starts_with(rest) {
            hold = hold.max(tail.len() - amp_pos);
        }
    }
    hold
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
            if text.is_char_boundary(start)
                && tag.is_char_boundary(len)
                && text[start..] == tag[..len]
            {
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
        let gt = trimmed.find('>')?;
        let mut cur = gt + 1;
        while cur < trimmed.len() {
            let rem = trimmed[cur..].trim_start();
            cur = trimmed.len() - rem.len();
            if rem.starts_with("</function>") {
                let after_fn = leading + cur + "</function>".len();
                if let Some(rel) = s[after_fn..].find(close_tag) {
                    return Some(after_fn + rel);
                }
                return None;
            }
            let Some(after_param) = rem.strip_prefix("<parameter=") else {
                break;
            };
            let pgt = after_param.find('>')?;
            let after_pgt = &after_param[pgt + 1..];
            let pend = after_pgt.find("</parameter>")?;
            cur += "<parameter=".len() + pgt + 1 + pend + "</parameter>".len();
        }
        if let Some(fn_end) = trimmed[cur..].rfind("</function>") {
            let after_fn = leading + cur + fn_end + "</function>".len();
            if let Some(rel) = s[after_fn..].find(close_tag) {
                return Some(after_fn + rel);
            }
        }
        return None;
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

fn json_escape_string_inner(s: &str) -> String {
    let encoded = serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string());
    encoded[1..encoded.len() - 1].to_string()
}

fn skip_ascii_ws(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    i
}

fn parse_json_string_literal(s: &str, start: usize) -> Option<(String, usize)> {
    let bytes = s.as_bytes();
    if bytes.get(start) != Some(&b'"') {
        return None;
    }
    let mut escape = false;
    let mut i = start + 1;
    while i < bytes.len() {
        let b = bytes[i];
        if escape {
            escape = false;
        } else if b == b'\\' {
            escape = true;
        } else if b == b'"' {
            let val = serde_json::from_str::<String>(&s[start..=i]).ok()?;
            return Some((val, i + 1));
        }
        i += 1;
    }
    None
}

fn skip_complete_json_value(s: &str, start: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    let b = *bytes.get(start)?;
    match b {
        b'"' => parse_json_string_literal(s, start).map(|(_, next)| next),
        b'{' | b'[' => {
            let mut depth = 0usize;
            let mut in_string = false;
            let mut escape = false;
            for (rel, &ch) in bytes[start..].iter().enumerate() {
                if in_string {
                    if escape {
                        escape = false;
                    } else if ch == b'\\' {
                        escape = true;
                    } else if ch == b'"' {
                        in_string = false;
                    }
                    continue;
                }
                match ch {
                    b'"' => in_string = true,
                    b'{' | b'[' => depth += 1,
                    b'}' | b']' => {
                        depth = depth.saturating_sub(1);
                        if depth == 0 {
                            return Some(start + rel + 1);
                        }
                    }
                    _ => {}
                }
            }
            None
        }
        _ => {
            let mut i = start;
            while i < bytes.len()
                && !bytes[i].is_ascii_whitespace()
                && bytes[i] != b','
                && bytes[i] != b'}'
                && bytes[i] != b']'
            {
                i += 1;
            }
            if i == bytes.len() || i == start {
                None
            } else {
                Some(i)
            }
        }
    }
}

fn deref_schema_depth<'a>(root: &'a Value, mut node: &'a Value, mut depth: usize) -> &'a Value {
    while depth < 16 {
        let Some(r) = node.get("$ref").and_then(Value::as_str) else {
            break;
        };
        let Some(resolved) = crate::schema::resolve_json_pointer(root, r) else {
            break;
        };
        node = resolved;
        depth += 1;
    }
    node
}

fn find_tool_property_schema<'a>(
    root: &'a Value,
    params: &'a Value,
    key: &str,
    depth: usize,
) -> Option<&'a Value> {
    if depth > 16 {
        return None;
    }
    let resolved = deref_schema_depth(root, params, depth);
    let obj = resolved.as_object()?;
    if let Some(props) = obj.get("properties").and_then(Value::as_object)
        && let Some(prop) = props.get(key)
    {
        return Some(deref_schema_depth(root, prop, depth + 1));
    }
    for union_key in ["oneOf", "anyOf", "allOf"] {
        if let Some(arr) = obj.get(union_key).and_then(Value::as_array) {
            for alt in arr {
                if let Some(found) = find_tool_property_schema(root, alt, key, depth + 1) {
                    return Some(found);
                }
            }
        }
    }
    None
}

fn xml_schema_text_kinds(root: &Value, schema: Option<&Value>, depth: usize) -> (bool, bool) {
    if depth > 16 {
        return (false, false);
    }
    let Some(raw_schema) = schema else {
        return (false, false);
    };
    let resolved = deref_schema_depth(root, raw_schema, depth);
    let Some(obj) = resolved.as_object() else {
        return (false, false);
    };
    if let Some(en) = obj.get("enum").and_then(Value::as_array)
        && !en.is_empty()
    {
        if en.iter().all(|v| v.is_string() || v.is_null()) {
            let has_str = en.iter().any(Value::is_string);
            let has_null = en.iter().any(Value::is_null);
            return (has_str, has_null);
        }
        return (false, false);
    }
    if let Some(t) = obj.get("type") {
        if let Some(ts) = t.as_str() {
            return (ts == "string", ts == "null");
        }
        if let Some(arr) = t.as_array() {
            let all_str_or_null = !arr.is_empty()
                && arr
                    .iter()
                    .all(|v| matches!(v.as_str(), Some("string" | "null")));
            if all_str_or_null {
                let has_str = arr.iter().any(|v| v.as_str() == Some("string"));
                let has_null = arr.iter().any(|v| v.as_str() == Some("null"));
                return (has_str, has_null);
            }
        }
        return (false, false);
    }
    if obj.contains_key("enum")
        || obj.contains_key("const")
        || obj.contains_key("properties")
        || obj.contains_key("items")
    {
        return (false, false);
    }
    for union_key in ["anyOf", "oneOf", "allOf"] {
        if let Some(arr) = obj.get(union_key).and_then(Value::as_array)
            && !arr.is_empty()
        {
            if union_key == "allOf" && arr.len() != 1 {
                return (false, false);
            }
            let mut any_text = false;
            let mut any_null = false;
            for branch in arr {
                let (bt, bn) = xml_schema_text_kinds(root, Some(branch), depth + 1);
                if !bt && !bn {
                    return (false, false);
                }
                any_text |= bt;
                any_null |= bn;
            }
            return (any_text, any_null);
        }
    }
    (false, false)
}

fn decode_xml_param(raw: &str, root: Option<&Value>, schema: Option<&Value>) -> Value {
    let (is_text, is_null) = match root {
        Some(r) => xml_schema_text_kinds(r, schema, 0),
        None => (false, false),
    };
    if is_text {
        if is_null && raw.trim() == "null" {
            return Value::Null;
        }
        return Value::String(raw.to_string());
    }
    serde_json::from_str::<Value>(raw.trim()).unwrap_or_else(|_| Value::String(raw.to_string()))
}

fn find_json_tool_args_prefix(s: &str) -> Option<(String, Option<String>, usize)> {
    let bytes = s.as_bytes();
    if bytes.first() != Some(&b'{') {
        return None;
    }
    let mut i = skip_ascii_ws(bytes, 1);
    let mut name: Option<String> = None;
    let mut explicit_id: Option<String> = None;
    while i < bytes.len() {
        if bytes[i] == b'}' {
            return None;
        }
        let (key, after_key) = parse_json_string_literal(s, i)?;
        let colon = skip_ascii_ws(bytes, after_key);
        if bytes.get(colon) != Some(&b':') {
            return None;
        }
        let val_pos = skip_ascii_ws(bytes, colon + 1);
        if val_pos >= bytes.len() {
            return None;
        }
        match key.as_str() {
            "name" => {
                let (val, next) = parse_json_string_literal(s, val_pos)?;
                name = Some(val);
                i = next;
            }
            "id" => {
                let (val, next) = parse_json_string_literal(s, val_pos)?;
                explicit_id = Some(val);
                i = next;
            }
            "arguments" => {
                if bytes[val_pos] == b'{' {
                    return name.map(|n| (n, explicit_id, val_pos));
                }
                return None;
            }
            _ => {
                i = skip_complete_json_value(s, val_pos)?;
            }
        }
        i = skip_ascii_ws(bytes, i);
        if bytes.get(i) == Some(&b',') {
            i = skip_ascii_ws(bytes, i + 1);
        } else {
            return None;
        }
    }
    None
}
