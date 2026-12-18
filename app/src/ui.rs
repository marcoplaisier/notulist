//! The window: a sidebar of meetings, a recording page, and a page per meeting.

use rune::{Align, Cx, El, Icon, ScrollSpec, TextEdit, Tx, col, el, row, text, text_input};
use rune_kit::shell::{RowStatus, Sidebar, SidebarRow, SplitView, Toolbar};
use rune_kit::{
    Button, ButtonVariant, Callout, ControlSize, Dialog, IconButton, IconButtonVariant, Kit, Markdown, Progress,
    SegmentedControl, Select, SelectOption, Switch, TextArea,
};

use crate::app::{Kind, Page, State, Tab, clock};
use crate::corrections::{self, SpeakerNames};
use crate::identify;
use crate::notes;

static MIC: Icon = Icon {
    name: "notulist-mic",
    view: 16.0,
    body: r#"<rect x="6" y="2.5" width="4" height="7" rx="2" stroke="currentColor" stroke-width="1.2" fill="none"/><path d="M4 8a4 4 0 0 0 8 0M8 12v1.75" stroke="currentColor" stroke-width="1.2" stroke-linecap="round" fill="none"/>"#,
};

pub fn view(s: &State, cx: &mut Cx<State>) -> El {
    let k = Kit::neutral(cx.system_dark());
    let mut layer = Vec::new();
    let (title, body) = match &s.page {
        Page::Record => ("New recording".to_owned(), record_page(s, &k, &mut layer)),
        Page::Meeting(stem) => match s.open_meeting() {
            Some(m) => (m.title(), meeting_page(s, stem, &k, &mut layer)),
            None => ("Meeting".to_owned(), empty(&k, "This meeting's files are gone.")),
        },
    };
    let split = SplitView::new(body)
        .sidebar(&s.sidebar, |s: &mut State| &mut s.sidebar, sidebar(s, &k))
        .toolbar(Toolbar::new().title(title))
        .titlebar_inset(cx.titlebar_inset())
        .frame_inset(8.0)
        .toolbar_in_panel()
        .sidebar_padding(12.0, 10.0)
        .reduced_motion(cx.is_reduced_motion())
        .build(&k);
    rune_kit::root(split, layer)
}

fn sidebar(s: &State, k: &Kit) -> El {
    let recording = s.rec.as_ref().map(|r| r.stem.as_str());
    let new = SidebarRow::new(if recording.is_some() {
        "Recording…"
    } else {
        "New recording"
    })
    .icon(&MIC)
    .height(32.0)
    .selected(s.page == Page::Record)
    .on_select(|s: &mut State, _| s.page = Page::Record);
    let new = match &s.rec {
        Some(r) => new.detail(clock(r.elapsed)),
        None => new,
    };
    let mut sb = Sidebar::new()
        .label("Meetings")
        .row_gap(2.0)
        .header(new.build(k).key("new"));
    for m in s.meetings.iter().filter(|m| Some(m.stem.as_str()) != recording) {
        let stem = m.stem.clone();
        let (subtitle, status) = match s.pending(&m.stem) {
            Some((kind, true)) => (kind.verb().to_owned() + "…", Some(RowStatus::Busy)),
            Some((_, false)) => ("Waiting".to_owned(), None),
            None if s.errors.contains_key(&m.stem) => ("Needs attention".to_owned(), Some(RowStatus::Attention)),
            None => (m.stage().to_owned(), None),
        };
        let mut r = SidebarRow::new(m.title())
            .subtitle(subtitle)
            .height(42.0)
            .selected(s.page == Page::Meeting(m.stem.clone()))
            .on_select(move |s: &mut State, _| s.open(&stem));
        if let Some(status) = status {
            r = r.status(status);
        }
        sb = sb.child(r.build(k).key(format!("meeting/{}", m.stem)));
    }
    sb.build(k)
}

// ---- Recording ------------------------------------------------------------------------------

fn record_page(s: &State, k: &Kit, layer: &mut Vec<El>) -> El {
    let c = &k.c;
    let recording = s.rec.is_some();

    let options: Vec<SelectOption> = s
        .devices
        .iter()
        .map(|d| SelectOption::new(d.id.as_str(), d.name.as_str()))
        .collect();
    let device = Select::options("device", &options)
        .current(s.device.as_deref())
        .placeholder("System default microphone")
        .open(s.device_open)
        .disabled(recording)
        .on_toggle(|s: &mut State| s.device_open = !s.device_open)
        .on_close(|s: &mut State| s.device_open = false)
        .on_choose(|s: &mut State, id: &str, _: &mut Tx| {
            s.device = Some(id.to_owned());
            s.device_open = false;
        })
        .build(k, layer);

    let (elapsed, level, paused) = s
        .rec
        .as_ref()
        .map_or((0.0, 0.0, false), |r| (r.elapsed, r.level, r.paused));
    let red = rune::oklch(0.62, 0.2, 25.0);
    let button = el()
        .key("record-button")
        .role("button")
        .label(if recording { "Stop recording" } else { "Start recording" })
        .focusable(true)
        .size(88.0, 88.0)
        .radius(44.0)
        .center()
        .border(3.0, c.border_base)
        .fill(c.layer_01)
        .on_press(|s: &mut State| {
            if s.rec.is_some() {
                s.stop_recording()
            } else {
                s.start_recording()
            }
        })
        .child(if recording {
            el().size(30.0, 30.0).radius(6.0).fill(red)
        } else {
            el().size(60.0, 60.0).radius(30.0).fill(red)
        });

    let meter = el().key("meter").w(280.0).h(6.0).radius(3.0).fill(c.layer_02).child(
        el().h_full()
            .w(280.0 * level)
            .radius(3.0)
            .fill(if level > 0.9 { red } else { c.text_muted }),
    );

    let status = if !recording {
        "Ready".to_owned()
    } else if paused {
        format!("Paused at {}", clock(elapsed))
    } else {
        clock(elapsed)
    };

    let mut page = col()
        .key("record-page")
        .w_full()
        .h_full()
        .items_center()
        .justify_center()
        .gap(20.0)
        .padding(24.0)
        .child(
            col()
                .w(320.0)
                .gap(6.0)
                .child(text("Microphone").font(k.ty.small).color(c.text_muted))
                .child(device),
        )
        .child(button)
        .child(
            text(status)
                .key("rec-clock")
                .font(rune::tok::type_::TITLE.mono())
                .color(c.text_base),
        )
        .child(meter);

    if recording {
        page = page.child(
            Button::new(if paused { "Resume" } else { "Pause" })
                .variant(ButtonVariant::Neutral)
                .on_press(|s: &mut State| s.toggle_pause())
                .build(k)
                .key("pause"),
        );
    }
    if s.microphone_silent() {
        page = page.child(
            Callout::warning()
                .title("No sound from this microphone")
                .description("It has delivered only digital silence for a few seconds. Check that it is plugged in and not muted, or pick another input.")
                .build(k)
                .max_w(420.0)
                .key("silent"),
        );
    }
    if let Some(e) = &s.rec_error {
        page = page.child(
            Callout::danger()
                .title("Recording problem")
                .description(e.clone())
                .build(k)
                .max_w(420.0)
                .key("rec-error"),
        );
    }
    page = page.child(
        Switch::new(s.auto_process)
            .label("Transcribe and summarise when I stop")
            .on_toggle(|s: &mut State| s.auto_process = !s.auto_process)
            .build(k)
            .key("auto"),
    );
    if s.rec.is_some() {
        page = page.child(
            captioned(
                "Extra instructions for the summary",
                instructions_field(&s.rec_instructions)
                    .on_edit(|s: &mut State| &mut s.rec_instructions)
                    .build(k)
                    .key("rec-instructions"),
                k,
            )
            .max_w(520.0),
        );
    }
    page
}

/// `control` with a small caption above it.
fn captioned(caption: &str, control: El, k: &Kit) -> El {
    col()
        .w_full()
        .gap(6.0)
        .child(text(caption.to_owned()).font(k.ty.small).color(k.c.text_muted))
        .child(control)
}

/// Extra instructions for a meeting's summary, saved as they are typed.
fn instructions_field(edit: &TextEdit) -> TextArea {
    TextArea::new(edit)
        .label("Extra instructions for the summary")
        .placeholder("For example: leave out the Christmas chat at the start")
        .auto_grow(1, 5)
        .width(None)
        .on_key_preview(|s: &mut State, _, _| {
            s.save_instructions_soon();
            false
        })
}

static PLAY: Icon = Icon {
    name: "notulist-play",
    view: 16.0,
    body: r#"<path d="M5 3.5v9l7.5-4.5z" fill="currentColor"/>"#,
};

static STOP: Icon = Icon {
    name: "notulist-stop",
    view: 16.0,
    body: r#"<rect x="4.5" y="4.5" width="7" height="7" rx="1" fill="currentColor"/>"#,
};

/// Asks who the open meeting's unnamed speakers are: a few things each said, playable, and a
/// name field with names from earlier meetings to pick.
fn identify_panel(s: &State, k: &Kit) -> El {
    let c = &k.c;
    let unnamed = s.unnamed_speakers();
    let header = row()
        .w_full()
        .gap(12.0)
        .align(Align::Center)
        .child(
            col()
                .grow(1.0)
                .min_w(0.0)
                .gap(2.0)
                .child(text("Who was speaking?").font(k.ty.ui).color(c.text_base))
                .child(
                    text(format!(
                        "{} not named yet. Listen to what each said and give them a name: the transcript and notes change at once, without summarising again.",
                        if unnamed.len() == 1 { "1 speaker is".to_owned() } else { format!("{} speakers are", unnamed.len()) }
                    ))
                    .font(k.ty.small)
                    .color(c.text_muted)
                    .wrap(),
                ),
        )
        .child(
            Button::new("Skip")
                .variant(ButtonVariant::Ghost)
                .control_size(ControlSize::Small)
                .on_press(|s: &mut State| s.set_identify_skipped(true))
                .build(k)
                .key("identify-skip"),
        );
    let mut panel = col()
        .key("identify")
        .w_full()
        .gap(16.0)
        .padding(14.0)
        .radius(k.radius.md)
        .fill(c.layer_02)
        .child(header);

    let stem = match &s.page {
        Page::Meeting(stem) => stem.clone(),
        Page::Record => String::new(),
    };
    for label in unnamed {
        let mut block = col()
            .key(format!("who-{label}"))
            .w_full()
            .gap(6.0)
            .child(text(label.clone()).font(k.ty.small_medium).color(c.text_muted));
        for sample in identify::samples(&s.segments, s.transcript.as_deref().unwrap_or(""), &label) {
            let mut line = row().w_full().gap(8.0).align(Align::Start);
            if let Some((start, end)) = sample.at {
                let key = format!("{stem}/{label}/{start}");
                let playing = s.playing.as_ref().is_some_and(|p| p.key == key);
                let k2 = key.clone();
                line = line
                    .child(
                        IconButton::new(if playing { &STOP } else { &PLAY })
                            .label(if playing { "Stop" } else { "Play" })
                            .variant(IconButtonVariant::Ghost)
                            .control_size(ControlSize::Small)
                            .on_press(move |s: &mut State| s.toggle_play(&k2, start, end))
                            .build(k)
                            .key(format!("play-{key}")),
                    )
                    .child(text(clock(start)).font(k.ty.small).color(c.text_faint).w(44.0).mt(3.0));
            }
            line = line.child(
                text(sample.text)
                    .font(k.ty.small)
                    .color(c.text_base)
                    .wrap()
                    .grow(1.0)
                    .min_w(0.0)
                    .mt(3.0),
            );
            block = block.child(line);
        }

        let edit = s
            .identify_edits
            .get(&label)
            .cloned()
            .unwrap_or_else(|| TextEdit::new(""));
        let typed = edit.text.trim().to_owned();
        let (l1, l2, l3) = (label.clone(), label.clone(), label.clone());
        let mut naming = row()
            .w_full()
            .gap(8.0)
            .align(Align::Center)
            .child(
                field(&edit, &format!("name-{label}"), &format!("Name for {label}"), k)
                    .w(240.0)
                    .on_edit(move |s: &mut State| {
                        s.identify_edits.entry(l1.clone()).or_insert_with(|| TextEdit::new(""))
                    })
                    .on_submit(move |s: &mut State, _: &mut Tx| s.name_speaker(&l2, None)),
            )
            .child(
                Button::new("Save")
                    .variant(ButtonVariant::Neutral)
                    .control_size(ControlSize::Small)
                    .disabled(typed.is_empty())
                    .on_press(move |s: &mut State| s.name_speaker(&l3, None))
                    .build(k)
                    .key(format!("name-save-{label}")),
            );
        for name in identify::suggestions(&s.known_names, &typed, 5) {
            let key = format!("pick-{label}-{name}");
            let (label, picked) = (label.clone(), name.clone());
            naming = naming.child(
                Button::new(name.clone())
                    .variant(ButtonVariant::Ghost)
                    .control_size(ControlSize::Small)
                    .on_press(move |s: &mut State| s.name_speaker(&label, Some(&picked)))
                    .build(k)
                    .key(key),
            );
        }
        panel = panel.child(block.child(naming));
    }
    if let Some((note, problem)) = &s.fix_note {
        panel =
            panel.child(
                text(note.clone())
                    .font(k.ty.small)
                    .color(if *problem { c.danger.fg } else { c.text_muted }),
            );
    }
    panel
}

// ---- A meeting ------------------------------------------------------------------------------

fn meeting_page(s: &State, stem: &str, k: &Kit, layer: &mut Vec<El>) -> El {
    let c = &k.c;
    let Some(m) = s.open_meeting() else { return empty(k, "") };
    let pending = s.pending(stem);
    let busy = pending.is_some();

    let transcribe = {
        let stem = stem.to_owned();
        Button::new(if m.transcript { "Transcribe again" } else { "Transcribe" })
            .variant(if m.transcript {
                ButtonVariant::Neutral
            } else {
                ButtonVariant::Contrast
            })
            .control_size(ControlSize::Regular)
            .disabled(busy || !m.audio)
            .on_press(move |s: &mut State| s.enqueue(&stem, Kind::Transcribe))
            .build(k)
            .key("transcribe")
    };
    let summarize = {
        let stem = stem.to_owned();
        Button::new(if m.notes.is_some() {
            "Summarise again"
        } else {
            "Summarise"
        })
        .variant(if m.transcript && m.notes.is_none() {
            ButtonVariant::Contrast
        } else {
            ButtonVariant::Neutral
        })
        .control_size(ControlSize::Regular)
        .disabled(busy || !m.transcript)
        .on_press(move |s: &mut State| s.enqueue(&stem, Kind::Summarize))
        .build(k)
        .key("summarize")
    };
    let reveal = {
        let path = s.paths.audio(stem);
        let folder = s.paths.root.clone();
        Button::new("Show in folder")
            .variant(ButtonVariant::Ghost)
            .control_size(ControlSize::Regular)
            .on_press(move |_: &mut State, tx: &mut Tx| {
                let _ = if path.exists() {
                    tx.reveal_path(&path)
                } else {
                    tx.open_path(&folder)
                };
            })
            .build(k)
            .key("reveal")
    };
    let mut actions = row()
        .w_full()
        .gap(8.0)
        .items_center()
        .child(transcribe)
        .child(summarize);
    if s.has_diarization_token() {
        actions = actions.child(
            Switch::new(s.diarize)
                .label("Identify speakers")
                .on_toggle(|s: &mut State| s.diarize = !s.diarize)
                .build(k)
                .key("diarize")
                .ml(8.0),
        );
    }
    let recording_this = s.rec.as_ref().is_some_and(|r| r.stem == stem);
    let delete = Button::new("Delete")
        .variant(ButtonVariant::Ghost)
        .control_size(ControlSize::Regular)
        .disabled(busy || recording_this)
        .on_press(|s: &mut State| s.confirm_delete = true)
        .build(k)
        .key("delete");
    let confirm = row()
        .w_full()
        .padding(16.0)
        .gap(8.0)
        .justify_end()
        .child(
            Button::new("Cancel")
                .variant(ButtonVariant::Ghost)
                .on_press(|s: &mut State| s.confirm_delete = false)
                .build(k)
                .key("delete-cancel"),
        )
        .child(
            Button::new("Delete meeting")
                .variant(ButtonVariant::Danger)
                .on_press(|s: &mut State| s.delete_meeting())
                .build(k)
                .key("delete-confirm"),
        );
    Dialog::new("delete-dialog", "Delete this meeting?")
        .description(if m.notes.is_some() {
            "The recording and transcript are deleted permanently. The notes go to the Obsidian trash, where you can restore them."
        } else {
            "The recording and transcript are deleted permanently."
        })
        .width(420.0)
        .fit()
        .open(s.confirm_delete)
        .on_close(|s: &mut State| s.confirm_delete = false)
        .child(confirm)
        .build(k, layer);
    actions = actions.child(el().grow(1.0)).child(reveal).child(delete);

    let mut page = col()
        .key("meeting-page")
        .w_full()
        .h_full()
        .min_h(0.0)
        .padding(20.0)
        .gap(14.0)
        .child(actions);

    if let Some((kind, running)) = pending {
        let (label, detail) = match (&s.job, running) {
            (Some(job), true) => (job.status.clone(), clock(job.elapsed)),
            _ => (
                format!("Waiting to start {}", kind.verb().to_lowercase()),
                String::new(),
            ),
        };
        let stem = stem.to_owned();
        page = page.child(
            row()
                .key("job")
                .w_full()
                .gap(12.0)
                .items_center()
                .padding(12.0)
                .radius(k.radius.md)
                .fill(c.layer_01)
                .child(
                    col()
                        .grow(1.0)
                        .shrink()
                        .gap(6.0)
                        .child(Progress::new(None).label(label).value_text(detail).build(k)),
                )
                .child(
                    Button::new("Cancel")
                        .variant(ButtonVariant::Ghost)
                        .on_press(move |s: &mut State| s.cancel(&stem))
                        .build(k)
                        .key("cancel"),
                ),
        );
    }
    if let Some(e) = s.errors.get(stem) {
        page = page.child(
            Callout::danger()
                .title("Something went wrong")
                .description(e.clone())
                .wrap_anywhere()
                .build(k)
                .key("error"),
        );
    }

    let tabs = SegmentedControl::new(&["Notes", "Transcript"], Some(if s.tab == Tab::Notes { 0 } else { 1 }))
        .key("tabs")
        .label("Show")
        .on_pick(|s: &mut State, i: usize, _: &mut Tx| s.tab = if i == 0 { Tab::Notes } else { Tab::Transcript })
        .build(k);
    page = page.child(tabs);
    if s.tab == Tab::Transcript && s.transcript.is_some() {
        page = page.child(corrections_panel(s, k));
    }
    if s.tab == Tab::Notes && m.transcript {
        page = page.child(captioned(
            "Extra instructions for the summary",
            instructions_field(&s.instructions)
                .on_edit(|s: &mut State| &mut s.instructions)
                .build(k)
                .key("instructions"),
            k,
        ));
    }
    if s.tab == Tab::Notes
        && s.notes.is_some()
        && let Some(path) = &m.notes
    {
        let line = s
            .notices
            .get(stem)
            .cloned()
            .unwrap_or_else(|| crate::app::relative(path, &s.paths.vault()));
        page = page.child(text(line).font(k.ty.small).color(k.c.text_muted).key("note-path"));
    }

    let summarising = s
        .job
        .as_ref()
        .filter(|j| j.step.stem == stem && j.step.kind == Kind::Summarize);
    let content = match s.tab {
        Tab::Notes => match (summarising, &s.notes) {
            (Some(job), _) if !job.live.is_empty() => Markdown::new(notes::split_title(&job.live).1.to_owned())
                .key("notes-live")
                .build(k),
            (_, Some(text)) => Markdown::new(notes::body(text).to_owned()).key("notes").build(k),
            _ if m.transcript => empty(k, "No notes yet. Summarise the transcript to write them."),
            _ => empty(k, "No notes yet. Transcribe the recording first."),
        },
        Tab::Transcript => match &s.transcript {
            Some(t) => transcript_view(t, &s.speaker_names, s.transcript_editable(), k),
            None => empty(k, "No transcript yet."),
        },
    };
    page.child(
        col()
            .key(if s.tab == Tab::Notes {
                "notes-scroll"
            } else {
                "transcript-scroll"
            })
            .w_full()
            .grow(1.0)
            .min_h(0.0)
            .scroll(ScrollSpec {
                stick_bottom: summarising.is_some_and(|j| !j.live.is_empty()),
            })
            .gap(16.0)
            .children((s.identify_wanted() && pending.is_none()).then(|| identify_panel(s, k).max_w(860.0)))
            .child(col().w_full().max_w(860.0).pb(24.0).child(content)),
    )
}

/// A text field in the corrections panel.
fn field(edit: &TextEdit, key: &str, placeholder: &str, k: &Kit) -> El {
    let c = &k.c;
    text_input(edit, k.ty.ui)
        .key(key.to_owned())
        .label(placeholder.to_owned())
        .placeholder(placeholder.to_owned(), c.text_faint)
        .color(c.text_base)
        .align_y(Align::Center)
        .h(32.0)
        .px(10.0)
        .radius(k.radius.md)
        .fill(c.layer_01)
        .border(1.0, c.border_base)
}

/// Speaker names and word corrections, above the transcript.
fn corrections_panel(s: &State, k: &Kit) -> El {
    let c = &k.c;
    let editable = s.transcript_editable();
    let transcript = s.transcript.as_deref().unwrap_or("");
    let mut panel = col()
        .key("corrections")
        .w_full()
        .gap(10.0)
        .padding(12.0)
        .radius(k.radius.md)
        .fill(c.layer_01);

    let speakers = corrections::speakers(transcript, &s.speaker_names);
    if !speakers.is_empty() {
        let mut list = row()
            .w_full()
            .gap(6.0)
            .items_center()
            .wrap()
            .child(text("Speakers").font(k.ty.small_medium).color(c.text_muted).mr(4.0));
        for who in speakers {
            if s.renaming.as_deref() == Some(who.as_str()) {
                let placeholder = format!("Name for {who}");
                list = list
                    .child(text(format!("{who} →")).font(k.ty.ui).color(c.text_muted))
                    .child(
                        field(&s.rename, "rename", &placeholder, k)
                            .w(200.0)
                            .on_edit(|s: &mut State| &mut s.rename)
                            .on_submit(|s: &mut State, _| s.finish_rename())
                            .on_escape(|s: &mut State, _| s.cancel_rename()),
                    );
            } else {
                let name = who.clone();
                list = list.child(
                    Button::new(who.clone())
                        .variant(ButtonVariant::Ghost)
                        .disabled(!editable)
                        .on_press(move |s: &mut State| s.start_rename(&name))
                        .build(k)
                        .key(format!("speaker/{who}")),
                );
            }
        }
        if editable && !s.identify_wanted() && !s.unnamed_speakers().is_empty() {
            list = list.child(el().grow(1.0)).child(
                Button::new("Who was speaking?")
                    .variant(ButtonVariant::Neutral)
                    .control_size(ControlSize::Small)
                    .on_press(|s: &mut State| {
                        s.set_identify_skipped(false);
                        s.tab = Tab::Notes;
                    })
                    .build(k)
                    .key("identify-again"),
            );
        }
        panel = panel.child(list);
    }

    let wrong = s.fix_wrong.text.trim();
    let right = s.fix_right.text.trim();
    let found = s.fix_matches();
    let ready = editable && !wrong.is_empty() && !right.is_empty() && wrong != right;
    let label = match (wrong.is_empty(), found) {
        (true, _) => "Replace all".to_owned(),
        (false, 0) if s.fix_remember => "Save for future".to_owned(),
        (false, 0) => "Not found".to_owned(),
        (false, n) => format!("Replace all ({n})"),
    };
    panel = panel.child(
        row()
            .w_full()
            .gap(8.0)
            .items_center()
            .child(
                field(&s.fix_wrong, "fix-wrong", "Wrong word", k)
                    .w(200.0)
                    .on_edit(|s: &mut State| &mut s.fix_wrong)
                    .on_submit(|s: &mut State, _| s.correct()),
            )
            .child(text("→").font(k.ty.ui).color(c.text_muted))
            .child(
                field(&s.fix_right, "fix-right", "Right word", k)
                    .w(200.0)
                    .on_edit(|s: &mut State| &mut s.fix_right)
                    .on_submit(|s: &mut State, _| s.correct()),
            )
            .child(
                Button::new(label)
                    .variant(ButtonVariant::Contrast)
                    .disabled(!ready || (found == 0 && !s.fix_remember))
                    .on_press(|s: &mut State| s.correct())
                    .build(k)
                    .key("fix-apply"),
            )
            .child(el().grow(1.0))
            .child(
                Switch::new(s.fix_remember)
                    .label("Remember for future transcripts")
                    .on_toggle(|s: &mut State| s.fix_remember = !s.fix_remember)
                    .build(k)
                    .key("fix-remember"),
            ),
    );
    if let Some((note, problem)) = &s.fix_note {
        panel = panel.child(
            text(note.clone())
                .key("fix-note")
                .font(k.ty.small)
                .color(if *problem { c.danger.fg } else { c.text_muted })
                .wrap(),
        );
    }
    panel
}

fn transcript_view(t: &str, names: &SpeakerNames, editable: bool, k: &Kit) -> El {
    let c = &k.c;
    t.lines()
        .filter(|l| !l.trim().is_empty())
        .enumerate()
        .fold(col().w_full().gap(8.0), |list, (i, line)| {
            // Diarised lines start with "SPEAKER_00:" or a name given to one: set the label apart
            // from the words, and let a click on it rename the speaker.
            let el = match corrections::speaker_of(line, names) {
                Some((who, said)) => col()
                    .gap(2.0)
                    .child({
                        let label = text(who.to_owned())
                            .font(k.ty.small_medium)
                            .color(c.text_muted)
                            .self_start();
                        if editable && who != corrections::UNKNOWN_SPEAKER {
                            let name = who.to_owned();
                            label
                                .role("button")
                                .label(format!("Rename {who}"))
                                .px(4.0)
                                .ml(-4.0)
                                .radius(4.0)
                                .hover_fill(c.layer_02)
                                .on_press(move |s: &mut State| s.start_rename(&name))
                        } else {
                            label
                        }
                    })
                    .child(
                        text(said.to_owned())
                            .font(k.ty.body)
                            .color(c.text_base)
                            .wrap()
                            .selectable(true),
                    ),
                None => col().child(
                    text(line.to_owned())
                        .font(k.ty.body)
                        .color(c.text_base)
                        .wrap()
                        .selectable(true),
                ),
            };
            list.child(el.key(format!("line-{i}")))
        })
}

fn empty(k: &Kit, message: &str) -> El {
    col()
        .w_full()
        .py(40.0)
        .items_center()
        .child(text(message.to_owned()).font(k.ty.body).color(k.c.text_muted))
}
