import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type FormEvent,
  type KeyboardEvent as ReactKeyboardEvent
} from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import rehypeHighlight from "rehype-highlight";
import "highlight.js/styles/github-dark.css";

type Conversation = {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  is_archived: boolean;
};

type Message = {
  id: string;
  role: "user" | "assistant";
  content: string;
  created_at?: string;
};

type ModelInfo = {
  name: string;
  status: string;
  parameters?: number;
  layers?: number;
  attention_heads?: number;
  embedding_dimension?: number;
  context_length?: number;
  vocabulary_size?: number;
  device?: string;
  checkpoint_step?: number | null;
  validation_loss?: number | null;
  tokenizer_fingerprint_verified?: boolean;
  instruction_tuned?: boolean;
  training_method?: string;
  external_llm?: boolean;
  error?: string;
};

type GenerationSettings = {
  system_prompt: string;
  temperature: number;
  top_k: number;
  top_p: number;
  max_new_tokens: number;
};

const DEFAULT_SYSTEM_PROMPT =
  "You are MiniGPT, a helpful and accurate assistant. Be clear and concise. Admit uncertainty.";
const LEGACY_DEFAULT_SYSTEM_PROMPT =
  "You are MiniGPT, a concise and careful conversational assistant. Answer using the information you know. If you are uncertain, say so. Do not invent facts, sources, or capabilities.";

const DEFAULT_SETTINGS: GenerationSettings = {
  system_prompt: DEFAULT_SYSTEM_PROMPT,
  temperature: 0.7,
  top_k: 40,
  top_p: 0.9,
  max_new_tokens: 128
};

const newId = () => crypto.randomUUID();

async function readError(response: Response): Promise<string> {
  try {
    const payload = await response.json();
    return payload.detail || payload.message || response.statusText;
  } catch {
    return response.statusText || "Request failed";
  }
}

function loadGenerationSettings(): GenerationSettings {
  try {
    const stored = localStorage.getItem("minigpt-generation-settings");
    if (!stored) return DEFAULT_SETTINGS;
    const parsed: unknown = JSON.parse(stored);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      return DEFAULT_SETTINGS;
    }

    const value = parsed as Partial<GenerationSettings>;
    const finiteNumber = (item: unknown): item is number =>
      typeof item === "number" && Number.isFinite(item);

    return {
      system_prompt:
        typeof value.system_prompt === "string"
          ? (
            value.system_prompt === LEGACY_DEFAULT_SYSTEM_PROMPT
              ? DEFAULT_SYSTEM_PROMPT
              : value.system_prompt.slice(0, 4000)
          )
          : DEFAULT_SETTINGS.system_prompt,
      temperature:
        finiteNumber(value.temperature)
        && value.temperature > 0
        && value.temperature <= 2
          ? value.temperature
          : DEFAULT_SETTINGS.temperature,
      top_k:
        Number.isInteger(value.top_k)
        && (value.top_k as number) >= 0
        && (value.top_k as number) <= 10000
          ? value.top_k as number
          : DEFAULT_SETTINGS.top_k,
      top_p:
        finiteNumber(value.top_p)
        && value.top_p > 0
        && value.top_p <= 1
          ? value.top_p
          : DEFAULT_SETTINGS.top_p,
      max_new_tokens:
        Number.isInteger(value.max_new_tokens)
        && (value.max_new_tokens as number) >= 1
        && (value.max_new_tokens as number) <= 4096
          ? value.max_new_tokens as number
          : DEFAULT_SETTINGS.max_new_tokens
    };
  } catch {
    return DEFAULT_SETTINGS;
  }
}


function formatParameters(value?: number): string {
  if (!value) return "—";
  if (value >= 1_000_000) return `${(value / 1_000_000).toFixed(2)}M`;
  if (value >= 1_000) return `${(value / 1_000).toFixed(1)}K`;
  return value.toLocaleString();
}

function parseSseFrame(frame: string): { event: string; data: any } | null {
  let event = "message";
  const data: string[] = [];
  for (const line of frame.split("\n")) {
    if (line.startsWith("event:")) event = line.slice(6).trim();
    if (line.startsWith("data:")) data.push(line.slice(5).trimStart());
  }
  if (!data.length) return null;
  try {
    return { event, data: JSON.parse(data.join("\n")) };
  } catch {
    return null;
  }
}

export default function App() {
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [model, setModel] = useState<ModelInfo | null>(null);
  const [search, setSearch] = useState("");
  const [showArchived, setShowArchived] = useState(false);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [copiedMessageId, setCopiedMessageId] = useState<string | null>(null);
  const [editingMessageId, setEditingMessageId] = useState<string | null>(null);
  const [settings, setSettings] = useState<GenerationSettings>(loadGenerationSettings);

  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const bottomRef = useRef<HTMLDivElement>(null);
  const abortRef = useRef<AbortController | null>(null);
  const skipHistoryLoadRef = useRef<string | null>(null);
  const conversationListRequestRef = useRef(0);
  const conversationMessagesRequestRef = useRef(0);
  const conversationQueryRef = useRef({ showArchived, search });
  conversationQueryRef.current = { showArchived, search };

  const loadConversations = useCallback(async () => {
    const requestId = ++conversationListRequestRef.current;
    const query = conversationQueryRef.current;
    try {
      const response = await fetch(
        `/api/conversations?archived=${query.showArchived}&search=${encodeURIComponent(query.search)}`
      );
      if (!response.ok) throw new Error(await readError(response));
      const rows: Conversation[] = await response.json();
      if (requestId === conversationListRequestRef.current) {
        setConversations(rows);
      }
    } catch (reason) {
      if (requestId === conversationListRequestRef.current) {
        setError(reason instanceof Error ? reason.message : "Could not load chat history.");
      }
    }
  }, []);

  const loadModel = useCallback(async () => {
    try {
      const response = await fetch("/api/model");
      if (!response.ok) throw new Error(await readError(response));
      setModel(await response.json());
    } catch {
      setModel({ name: "MiniGPT", status: "unavailable", external_llm: false });
    }
  }, []);

  const createNewChat = useCallback(() => {
    if (loading) return;
    setActiveId(null);
    setMessages([]);
    setInput("");
    setSearch("");
    setShowArchived(false);
    setEditingMessageId(null);
    setError("");
    setSidebarOpen(false);
    textareaRef.current?.focus();
  }, [loading]);

  useEffect(() => {
    const timer = window.setTimeout(() => {
      void loadConversations();
    }, search.trim() ? 180 : 0);
    return () => window.clearTimeout(timer);
  }, [loadConversations, search, showArchived]);

  useEffect(() => {
    void loadModel();
  }, [loadModel]);

  useEffect(() => {
    const handleShortcut = (event: globalThis.KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        if (!loading) createNewChat();
      }
    };
    window.addEventListener("keydown", handleShortcut);
    return () => window.removeEventListener("keydown", handleShortcut);
  }, [createNewChat]);

  useEffect(() => {
    if (!activeId) {
      setMessages([]);
      return;
    }
    if (skipHistoryLoadRef.current === activeId) {
      skipHistoryLoadRef.current = null;
      return;
    }
    const requestId = ++conversationMessagesRequestRef.current;
    let cancelled = false;
    void (async () => {
      try {
        const response = await fetch(`/api/conversations/${activeId}/messages`);
        if (!response.ok) throw new Error(await readError(response));
        const rows = await response.json();
        if (!cancelled && requestId === conversationMessagesRequestRef.current) {
          setMessages(rows.map((row: Message) => ({ ...row, id: row.id || newId() })));
          setError("");
        }
      } catch (reason) {
        if (!cancelled && requestId === conversationMessagesRequestRef.current) {
          setError(reason instanceof Error ? reason.message : "Could not load conversation.");
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [activeId]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: loading ? "auto" : "smooth" });
  }, [messages, loading]);

  useEffect(() => {
    try {
      localStorage.setItem("minigpt-generation-settings", JSON.stringify(settings));
    } catch {
      // Preferences are session-local when browser storage is unavailable.
    }
  }, [settings]);

  const openConversation = (id: string) => {
    if (loading) return;
    setActiveId(id);
    setSidebarOpen(false);
    setEditingMessageId(null);
    setInput("");
    setError("");
  };

  const updateAssistantMessage = (messageId: string, content: string) => {
    setMessages((current) =>
      current.map((message) =>
        message.id === messageId ? { ...message, content } : message
      )
    );
  };


  const beginEdit = (message: Message) => {
    if (loading || message.role !== "user") return;
    setEditingMessageId(message.id);
    setInput(message.content);
    setError("");
    textareaRef.current?.focus();
  };

  const cancelEdit = () => {
    setEditingMessageId(null);
    setInput("");
  };

  const copyMessage = async (message: Message) => {
    try {
      await navigator.clipboard.writeText(message.content);
      setCopiedMessageId(message.id);
      setError("");
    } catch {
      setError("Clipboard access is unavailable in this browser context.");
    }
  };

  const sendMessage = async (event?: FormEvent) => {
    event?.preventDefault();
    const content = input.trim();
    if (!content || loading || model?.status !== "ready") return;

    setError("");
    setInput("");
    setLoading(true);
    // A pending history request must not replace the optimistic streaming
    // transcript after generation begins for this conversation.
    conversationMessagesRequestRef.current += 1;

    let conversationId = activeId;
    const editId = editingMessageId;
    const createdNewConversation = !activeId && !editId;
    if (createdNewConversation) {
      setSearch("");
      if (showArchived) setShowArchived(false);
    }
    const assistantId = newId();
    setEditingMessageId(null);
    let requestAccepted = false;

    try {
      if (!conversationId && !editId) {
        const created = await fetch("/api/conversations", { method: "POST" });
        if (!created.ok) throw new Error(await readError(created));
        const conversation: Conversation = await created.json();
        conversationId = conversation.id;
        skipHistoryLoadRef.current = conversationId;
        setActiveId(conversationId);
        setConversations((current) => [conversation, ...current]);
      }
      if (!conversationId) {
        throw new Error("Select the conversation containing the message you want to edit.");
      }

      const assistantMessage: Message = {
        id: assistantId,
        role: "assistant",
        content: ""
      };
      if (editId) {
        setMessages((current) => {
          const index = current.findIndex((message) => message.id === editId);
          if (index < 0) return current;
          const edited = { ...current[index], content };
          return [...current.slice(0, index), edited, assistantMessage];
        });
      } else {
        const userMessage: Message = {
          id: newId(),
          role: "user",
          content
        };
        setMessages((current) => [...current, userMessage, assistantMessage]);
      }

      const controller = new AbortController();
      abortRef.current = controller;
      const response = await fetch(
        editId
          ? `/api/conversations/${conversationId}/messages/${editId}`
          : `/api/conversations/${conversationId}/messages`,
        {
          method: editId ? "PATCH" : "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ content, ...settings }),
          signal: controller.signal
        }
      );
      if (!response.ok) throw new Error(await readError(response));
      requestAccepted = true;
      if (!response.body) throw new Error("Streaming is not available in this browser.");

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let assistantText = "";
      let streamError = "";
      let receivedTerminalEvent = false;

      const handleFrame = (frame: string) => {
        const parsed = parseSseFrame(frame);
        if (!parsed) return;
        if (parsed.event === "token") {
          assistantText += String(parsed.data.text || "");
          updateAssistantMessage(assistantId, assistantText);
        } else if (parsed.event === "done") {
          receivedTerminalEvent = true;
          const saved = parsed.data.message;
          if (saved?.content) assistantText = saved.content;
          updateAssistantMessage(assistantId, assistantText);
          void loadConversations();
        } else if (parsed.event === "error") {
          receivedTerminalEvent = true;
          streamError = parsed.data.message || "Generation failed.";
        }
      };

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        buffer = buffer.replace(/\r\n/g, "\n");
        let separator = buffer.indexOf("\n\n");
        while (separator >= 0) {
          const frame = buffer.slice(0, separator);
          buffer = buffer.slice(separator + 2);
          handleFrame(frame);
          separator = buffer.indexOf("\n\n");
        }
      }
      buffer += decoder.decode();
      if (buffer.trim()) handleFrame(buffer);
      if (!receivedTerminalEvent) {
        throw controller.signal.aborted
          ? new DOMException("Generation stopped.", "AbortError")
          : new Error("The generation stream ended before a completion event was received.");
      }

      if (streamError) {
        updateAssistantMessage(assistantId, assistantText || streamError);
        setError(streamError);
      }
    } catch (reason) {
      if (!requestAccepted) {
        // Restore the draft when the server never accepted the request; the
        // final history refresh cannot contain an unpersisted optimistic turn.
        setInput(content);
        if (editId) setEditingMessageId(editId);
      }
      if (reason instanceof DOMException && reason.name === "AbortError") {
        setError("Generation stopped.");
      } else {
        const message = reason instanceof Error ? reason.message : "Generation failed.";
        setError(message);
        setMessages((current) => {
          if (!current.length) return current;
          const last = current[current.length - 1];
          if (last.role === "assistant" && !last.content) {
            return current.slice(0, -1);
          }
          return current;
        });
      }
    } finally {
      abortRef.current = null;
      if (createdNewConversation) {
        const requestId = ++conversationListRequestRef.current;
        try {
          const listResponse = await fetch("/api/conversations?archived=false&search=");
          if (listResponse.ok) {
            const rows: Conversation[] = await listResponse.json();
            if (requestId === conversationListRequestRef.current) {
              setConversations(rows);
            }
          }
        } catch {
          // Preserve the visible list if refreshing the active chats fails.
        }
      } else {
        void loadConversations();
      }
      if (conversationId) {
        try {
          const historyResponse = await fetch(
            `/api/conversations/${conversationId}/messages`
          );
          if (historyResponse.ok) {
            setMessages(await historyResponse.json());
          }
        } catch {
          // Preserve the in-memory transcript if history refresh is unavailable.
        }
      }
      setLoading(false);
      textareaRef.current?.focus();
    }
  };

  const regenerateResponse = async () => {
    const lastMessage = messages[messages.length - 1];
    if (
      !activeId
      || loading
      || !lastMessage
      || (lastMessage.role !== "assistant" && lastMessage.role !== "user")
    ) {
      return;
    }
    const replaceLastAssistant = lastMessage.role === "assistant";
    setError("");
    setLoading(true);
    conversationMessagesRequestRef.current += 1;
    setEditingMessageId(null);
    const conversationId = activeId;
    const assistantId = newId();
    setMessages((current) => [
      ...(replaceLastAssistant ? current.slice(0, -1) : current),
      { id: assistantId, role: "assistant", content: "" }
    ]);

    try {
      const controller = new AbortController();
      abortRef.current = controller;
      const response = await fetch(
        `/api/conversations/${conversationId}/regenerate`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(settings),
          signal: controller.signal
        }
      );
      if (!response.ok) throw new Error(await readError(response));
      if (!response.body) throw new Error("Streaming is not available in this browser.");

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let assistantText = "";
      let streamError = "";
      let receivedTerminalEvent = false;

      const handleFrame = (frame: string) => {
        const parsed = parseSseFrame(frame);
        if (!parsed) return;
        if (parsed.event === "token") {
          assistantText += String(parsed.data.text || "");
          updateAssistantMessage(assistantId, assistantText);
        } else if (parsed.event === "done") {
          receivedTerminalEvent = true;
          const saved = parsed.data.message;
          if (saved?.content) assistantText = saved.content;
          updateAssistantMessage(assistantId, assistantText);
        } else if (parsed.event === "error") {
          receivedTerminalEvent = true;
          streamError = parsed.data.message || "Generation failed.";
        }
      };

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        buffer = buffer.replace(/\r\n/g, "\n");
        let separator = buffer.indexOf("\n\n");
        while (separator >= 0) {
          const frame = buffer.slice(0, separator);
          buffer = buffer.slice(separator + 2);
          handleFrame(frame);
          separator = buffer.indexOf("\n\n");
        }
      }
      buffer += decoder.decode();
      if (buffer.trim()) handleFrame(buffer);
      if (!receivedTerminalEvent) {
        throw controller.signal.aborted
          ? new DOMException("Generation stopped.", "AbortError")
          : new Error("The generation stream ended before a completion event was received.");
      }
      if (streamError) {
        updateAssistantMessage(assistantId, assistantText || streamError);
        setError(streamError);
      }
    } catch (reason) {
      if (reason instanceof DOMException && reason.name === "AbortError") {
        setError("Generation stopped.");
      } else {
        setError(reason instanceof Error ? reason.message : "Regeneration failed.");
      }
    } finally {
      abortRef.current = null;
      void loadConversations();
      try {
        const historyResponse = await fetch(
          `/api/conversations/${conversationId}/messages`
        );
        if (historyResponse.ok) setMessages(await historyResponse.json());
      } catch {
        // Keep the locally rendered result if refreshing history fails.
      }
      setLoading(false);
      textareaRef.current?.focus();
    }
  };

  const stopGeneration = () => {
    abortRef.current?.abort();
    abortRef.current = null;
  };

  const renameConversation = async (conversation: Conversation) => {
    if (loading) return;
    const title = window.prompt("Rename conversation", conversation.title);
    if (!title?.trim()) return;
    try {
      const response = await fetch(`/api/conversations/${conversation.id}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: title.trim() })
      });
      if (!response.ok) throw new Error(await readError(response));
      const renamed = await response.json();
      setConversations((current) =>
        current.map((item) => item.id === renamed.id ? renamed : item)
      );
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Rename failed.");
    }
  };

  const exportConversation = async (conversation: Conversation) => {
    try {
      const response = await fetch(
        `/api/conversations/${conversation.id}/export`
      );
      if (!response.ok) throw new Error(await readError(response));
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = `minigpt-conversation-${conversation.id}.json`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
      setError("");
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Conversation export failed.");
    }
  };

  const archiveConversation = async (conversation: Conversation) => {
    if (loading) return;
    const archived = !conversation.is_archived;
    try {
      const response = await fetch(
        `/api/conversations/${conversation.id}/archive`,
        {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ archived })
        }
      );
      if (!response.ok) throw new Error(await readError(response));
      setConversations((current) =>
        current.filter((item) => item.id !== conversation.id)
      );
      if (!archived) setShowArchived(false);
      if (archived && activeId === conversation.id) {
        setActiveId(null);
        setMessages([]);
        setInput("");
        setEditingMessageId(null);
      }
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Archive action failed.");
    }
  };

  const deleteConversation = async (conversation: Conversation) => {
    if (loading) return;
    if (!window.confirm(`Delete "${conversation.title}"?`)) return;
    try {
      const response = await fetch(`/api/conversations/${conversation.id}`, {
        method: "DELETE"
      });
      if (!response.ok) throw new Error(await readError(response));
      setConversations((current) =>
        current.filter((item) => item.id !== conversation.id)
      );
      if (activeId === conversation.id) {
        setActiveId(null);
        setMessages([]);
        setInput("");
        setEditingMessageId(null);
      }
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Delete failed.");
    }
  };

  const handleComposerKeyDown = (event: ReactKeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void sendMessage();
    }
  };

  const modelReady = model?.status === "ready";
  const currentConversation = conversations.find((item) => item.id === activeId);

  return (
    <div className={`app-shell ${sidebarOpen ? "sidebar-visible" : ""}`}>
      <div className="mobile-scrim" onClick={() => setSidebarOpen(false)} />
      <aside className="sidebar">
        <div className="brand-row">
          <div className="brand-mark">M</div>
          <div className="brand-copy">
            <strong>MiniGPT</strong>
            <span>LOCAL LANGUAGE MODEL</span>
          </div>
          <button className="icon-button mobile-close" onClick={() => setSidebarOpen(false)} aria-label="Close sidebar">×</button>
        </div>

        <button className="new-chat-button" onClick={createNewChat} disabled={loading}>
          <span className="plus-icon">+</span>
          <span>New chat</span>
          <kbd>⌘ K</kbd>
        </button>

        <div className="history-heading">
          <span>{showArchived ? "ARCHIVED CHATS" : "YOUR WORKSPACE"}</span>
          <div className="history-heading-actions">
            <span className="history-count">{conversations.length}</span>
            <button
              className="archive-filter"
              type="button"
              onClick={() => {
                setSearch("");
                setShowArchived((value) => !value);
              }}
            >
              {showArchived ? "Active" : "Archived"}
            </button>
          </div>
        </div>

        <div className="history-search">
          <span className="search-icon">⌕</span>
          <input
            value={search}
            onChange={(event) => setSearch(event.target.value)}
            maxLength={200}
            placeholder="Search conversations"
            aria-label="Search conversations"
          />
        </div>

        <div className="conversation-list">
          {conversations.length === 0 ? (
            <div className="no-conversations">
              {search
                ? "No matching conversations"
                : showArchived
                  ? "No archived conversations."
                  : "Your conversations will appear here."}
            </div>
          ) : (
            conversations.map((conversation) => (
              <div
                className={`conversation-item ${activeId === conversation.id ? "active" : ""}`}
                key={conversation.id}
              >
                <button
                  className="conversation-select"
                  onClick={() => openConversation(conversation.id)}
                  title={conversation.title}
                >
                  <span className="conversation-dot" />
                  <span>{conversation.title}</span>
                </button>
                <div className="conversation-actions">
                  <button
                    disabled={loading}
                    onClick={() => void renameConversation(conversation)}
                    aria-label="Rename conversation"
                    title="Rename"
                  >
                    ···
                  </button>
                  <button
                    disabled={loading}
                    onClick={() => void exportConversation(conversation)}
                    aria-label="Export conversation"
                    title="Export JSON"
                  >
                    ↓
                  </button>
                  <button
                    disabled={loading}
                    onClick={() => void archiveConversation(conversation)}
                    aria-label={conversation.is_archived ? "Restore conversation" : "Archive conversation"}
                    title={conversation.is_archived ? "Restore" : "Archive"}
                  >
                    {conversation.is_archived ? "↩" : "⇥"}
                  </button>
                  <button
                    disabled={loading}
                    onClick={() => void deleteConversation(conversation)}
                    aria-label="Delete conversation"
                    title="Delete"
                  >
                    ×
                  </button>
                </div>
              </div>
            ))
          )}
        </div>

        <div className="sidebar-bottom">
          <div className="local-status">
            <span className={`status-indicator ${modelReady ? "online" : "offline"}`} />
            <div>
              <strong>{modelReady ? (model?.instruction_tuned ? "Assistant model loaded" : "Base model loaded") : "Model unavailable"}</strong>
              <span>{modelReady ? `${formatParameters(model?.parameters)} parameters · ${model?.device}` : "Check checkpoint configuration"}</span>
            </div>
          </div>
          <div className="privacy-note">
            <span className="lock-symbol">⌑</span>
            <span>Local inference. No hosted LLM fallback.</span>
          </div>
        </div>
      </aside>

      <main className="main-panel">
        {modelReady && !model?.instruction_tuned && (
          <div className="model-training-warning" role="status">
            This checkpoint has not been marked as instruction fine-tuned. It can generate text, but it is not yet a reliable conversational assistant. Run the SFT pipeline before evaluating instruction-following quality.
          </div>
        )}
        {modelReady && model?.tokenizer_fingerprint_verified === false && (
          <div className="model-training-warning" role="status">
            Tokenizer pairing is unverified because this legacy checkpoint has no SHA-256 fingerprint. Keep using the tokenizer file that was originally paired with this checkpoint.
          </div>
        )}
        <header className="topbar">
          <div className="topbar-left">
            <button className="icon-button mobile-menu" onClick={() => setSidebarOpen(true)} aria-label="Open sidebar">☰</button>
            <div className="breadcrumb">
              <span>MiniGPT</span>
              <span className="breadcrumb-separator">/</span>
              <strong>{currentConversation?.title || "New conversation"}</strong>
            </div>
          </div>
          <div className="topbar-right">
            <div className={`model-pill ${modelReady ? "ready" : "unavailable"}`}>
              <span className="status-indicator" />
              {modelReady ? "Local model ready" : "Model unavailable"}
            </div>
            <button
              className={`settings-trigger ${settingsOpen ? "selected" : ""}`}
              onClick={() => setSettingsOpen((open) => !open)}
              aria-expanded={settingsOpen}
            >
              <span>⚙</span>
              <span>Generation</span>
            </button>
          </div>
          {settingsOpen && (
            <div className="settings-popover">
              <div className="settings-popover-header">
                <div>
                  <strong>Generation settings</strong>
                  <span>Sampling controls for this session</span>
                </div>
                <button className="icon-button" onClick={() => setSettingsOpen(false)} aria-label="Close settings">×</button>
              </div>
              <div className="system-prompt-control">
                <div className="system-prompt-heading">
                  <label htmlFor="system-prompt">System instructions</label>
                  <span>{settings.system_prompt.length}/4000</span>
                </div>
                <textarea
                  id="system-prompt"
                  rows={4}
                  maxLength={4000}
                  value={settings.system_prompt}
                  onChange={(event) => setSettings((value) => ({
                    ...value,
                    system_prompt: event.target.value
                  }))}
                  placeholder="Set the assistant's role, style, and response rules."
                />
              </div>
              <label className="setting-row">
                <span>Temperature <b>{settings.temperature.toFixed(2)}</b></span>
                <input type="range" min="0.1" max="1.5" step="0.05" value={settings.temperature} onChange={(event) => setSettings((value) => ({ ...value, temperature: Number(event.target.value) }))} />
              </label>
              <label className="setting-row">
                <span>Top-p <b>{settings.top_p.toFixed(2)}</b></span>
                <input type="range" min="0.1" max="1" step="0.05" value={settings.top_p} onChange={(event) => setSettings((value) => ({ ...value, top_p: Number(event.target.value) }))} />
              </label>
              <label className="setting-row">
                <span>Top-k <b>{settings.top_k === 0 ? "Off" : settings.top_k}</b></span>
                <input type="range" min="0" max="100" step="1" value={settings.top_k} onChange={(event) => setSettings((value) => ({ ...value, top_k: Number(event.target.value) }))} />
              </label>
              <label className="setting-row">
                <span>Maximum response tokens <b>{settings.max_new_tokens}</b></span>
                <input type="range" min="32" max="384" step="16" value={settings.max_new_tokens} onChange={(event) => setSettings((value) => ({ ...value, max_new_tokens: Number(event.target.value) }))} />
              </label>
              <button className="reset-settings" onClick={() => setSettings(DEFAULT_SETTINGS)}>Reset defaults</button>
              {model?.context_length && <p className="settings-footnote">Model context window: {model.context_length} tokens. Responses may be shorter when the prompt uses most of the context.</p>}
            </div>
          )}
        </header>

        <section className="chat-scroll-area">
          {messages.length === 0 ? (
            <div className="welcome-state">
              <div className="welcome-orb"><span>M</span></div>
              <div className="eyebrow">A SMALL MODEL. YOUR OWN ASSISTANT.</div>
              <h1>What can I help<br /><em>you think through?</em></h1>
              <p className="welcome-description">
                MiniGPT runs on its own locally loaded Transformer checkpoint.
                It is an experimental small language model, so verify important answers.
              </p>
              <div className="suggestion-grid">
                <button onClick={() => setInput("Explain how attention works in a Transformer, step by step.")}>
                  <span className="suggestion-icon">⌘</span>
                  <strong>Explain a concept</strong>
                  <span>Break down a technical idea</span>
                </button>
                <button onClick={() => setInput("Help me reason through a Python bug. Ask for the code if needed.")}>
                  <span className="suggestion-icon">{"</>"}</span>
                  <strong>Work through code</strong>
                  <span>Debug or explain a snippet</span>
                </button>
                <button onClick={() => setInput("Rewrite this paragraph to make it clearer and more concise: ")}>
                  <span className="suggestion-icon">✎</span>
                  <strong>Rewrite something</strong>
                  <span>Improve clarity and tone</span>
                </button>
                <button onClick={() => setInput("Summarize the following text into its key points: ")}>
                  <span className="suggestion-icon">≡</span>
                  <strong>Summarize text</strong>
                  <span>Extract the main ideas</span>
                </button>
              </div>
              {!modelReady && (
                <div className="model-warning">
                  <strong>The model is not ready.</strong>
                  <span>{model?.error || "The API could not load the local checkpoint and tokenizer."}</span>
                </div>
              )}
            </div>
          ) : (
            <div className="message-list">
              {messages.map((message) => (
                <article className={`message-row ${message.role}`} key={message.id}>
                  <div className={`message-avatar ${message.role}`}>
                    {message.role === "assistant" ? "M" : "Y"}
                  </div>
                  <div className="message-body">
                    <div className="message-author">
                      <strong>{message.role === "assistant" ? "MiniGPT" : "You"}</strong>
                      {message.role === "assistant" && <span className="local-tag">LOCAL MODEL</span>}
                      {message.role === "user" && activeId && !loading && (
                        <>
                          <button
                            className="message-action"
                            onClick={() => beginEdit(message)}
                            type="button"
                          >
                            Edit
                          </button>
                          {messages[messages.length - 1]?.id === message.id && (
                            <button
                              className="message-action"
                              onClick={() => void regenerateResponse()}
                              type="button"
                            >
                              Retry
                            </button>
                          )}
                        </>
                      )}
                      {message.role === "assistant"
                        && activeId
                        && !loading
                        && messages[messages.length - 1]?.id === message.id && (
                          <button
                            className="message-action"
                            onClick={() => void regenerateResponse()}
                            type="button"
                          >
                            Regenerate
                          </button>
                      )}
                      <button
                        className="message-copy"
                        onClick={() => void copyMessage(message)}
                        type="button"
                        aria-label={`Copy ${message.role} message`}
                      >
                        {copiedMessageId === message.id ? "Copied" : "Copy"}
                      </button>
                    </div>
                    <div className="message-content">
                      {message.role === "assistant" && !message.content && loading ? (
                        <div className="typing-indicator"><i /><i /><i /></div>
                      ) : message.role === "assistant" ? (
                        <ReactMarkdown
                          remarkPlugins={[remarkGfm]}
                          rehypePlugins={[rehypeHighlight]}
                        >
                          {message.content}
                        </ReactMarkdown>
                      ) : (
                        <p>{message.content}</p>
                      )}
                    </div>
                  </div>
                </article>
              ))}
              <div ref={bottomRef} />
            </div>
          )}
        </section>

        <div className="composer-wrap">
          {editingMessageId && (
            <div className="editing-notice">
              <span>Editing a previous message. Later turns will be removed.</span>
              <button type="button" onClick={cancelEdit}>Cancel</button>
            </div>
          )}
          {error && <div className="inline-error"><span>!</span>{error}<button onClick={() => setError("")}>Dismiss</button></div>}
          <form className="composer" onSubmit={(event) => void sendMessage(event)}>
            <textarea
              ref={textareaRef}
              value={input}
              onChange={(event) => setInput(event.target.value)}
              onKeyDown={handleComposerKeyDown}
              placeholder={modelReady ? "Message MiniGPT..." : "The local model is unavailable"}
              rows={1}
              disabled={!modelReady || loading}
              aria-label="Message MiniGPT"
            />
            <div className="composer-bottom">
              <div className="composer-hint">
                <span>↵</span> to send <span className="hint-divider">·</span> Shift + ↵ for new line
              </div>
              {loading ? (
                <button type="button" className="send-button stop-button" onClick={stopGeneration}>
                  <span>■</span> Stop
                </button>
              ) : (
                <button type="submit" className="send-button" disabled={!input.trim() || !modelReady}>
                  <span>↑</span> {editingMessageId ? "Save & resend" : "Send"}
                </button>
              )}
            </div>
          </form>
          <div className="composer-disclaimer">
            MiniGPT can make mistakes. Its knowledge and reasoning are limited by its training data and model size.
          </div>
        </div>
      </main>
    </div>
  );
}
