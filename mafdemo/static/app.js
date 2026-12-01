const ROLE_META = {
  coordinator: { label: "项目主管", initials: "主" },
  product: { label: "需求分析师", initials: "需" },
  architect: { label: "架构师", initials: "架" },
  engineer: { label: "工程师", initials: "码" },
  reviewer: { label: "审查员", initials: "审" },
  user: { label: "你", initials: "你" },
};

const state = {
  sessionId: crypto.randomUUID(),
  busy: false,
  pendingApproval: null,
  messageNodes: new Map(),
  activeParticipant: null,
};

const elements = {
  connection: document.querySelector("#connection"),
  setupBanner: document.querySelector("#setup-banner"),
  roleList: document.querySelector("#role-list"),
  memberCount: document.querySelector("#member-count"),
  conversation: document.querySelector("#conversation"),
  welcome: document.querySelector("#welcome"),
  composer: document.querySelector("#composer"),
  prompt: document.querySelector("#prompt"),
  sendButton: document.querySelector("#send-button"),
  liveState: document.querySelector("#live-state"),
  liveLabel: document.querySelector("#live-label"),
  messageTemplate: document.querySelector("#message-template"),
};

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function renderMarkdown(value) {
  const escaped = escapeHtml(value);
  const blocks = escaped.split(/```/);
  return blocks
    .map((block, index) => {
      if (index % 2 === 1) {
        return `<pre><code>${block.replace(/^\w+\n/, "")}</code></pre>`;
      }
      return block
        .split(/\n{2,}/)
        .filter(Boolean)
        .map((paragraph) => {
          const inline = paragraph
            .replace(/`([^`]+)`/g, "<code>$1</code>")
            .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
            .replace(/\n/g, "<br>");
          return `<p>${inline}</p>`;
        })
        .join("");
    })
    .join("");
}

function roleMeta(author) {
  return ROLE_META[author] || {
    label: author || "Agent",
    initials: (author || "A").slice(0, 1).toUpperCase(),
  };
}

function setBusy(busy, label = "团队协作中") {
  state.busy = busy;
  elements.sendButton.disabled = busy;
  elements.prompt.disabled = busy;
  elements.liveState.classList.toggle("running", busy);
  elements.liveState.classList.remove("waiting");
  elements.liveLabel.textContent = busy ? label : "等待任务";
  document.querySelectorAll(".role").forEach((node) => node.classList.remove("active"));
  if (busy && state.activeParticipant) {
    document.querySelector(`.role[data-author="${state.activeParticipant}"]`)?.classList.add("active");
  }
}

function setWaiting(label = "等待审批") {
  state.busy = false;
  elements.sendButton.disabled = true;
  elements.prompt.disabled = true;
  elements.liveState.classList.remove("running");
  elements.liveState.classList.add("waiting");
  elements.liveLabel.textContent = label;
}

function setIdle() {
  state.busy = false;
  elements.sendButton.disabled = false;
  elements.prompt.disabled = false;
  elements.liveState.classList.remove("running", "waiting");
  elements.liveLabel.textContent = "等待任务";
  document.querySelectorAll(".role").forEach((node) => node.classList.remove("active"));
}

function scrollToBottom() {
  elements.conversation.scrollTo({
    top: elements.conversation.scrollHeight,
    behavior: "smooth",
  });
}

function hideWelcome() {
  elements.welcome?.classList.add("hidden");
}

function createMessage(messageId, author) {
  hideWelcome();
  const existing = state.messageNodes.get(messageId);
  if (existing) return existing;

  const meta = roleMeta(author);
  const fragment = elements.messageTemplate.content.cloneNode(true);
  const node = fragment.querySelector(".message");
  node.dataset.author = author;
  node.dataset.messageId = messageId;
  node.querySelector(".avatar").textContent = meta.initials;
  node.querySelector(".message-author").textContent = meta.label;
  node.querySelector(".message-role").textContent = author.toUpperCase();
  node.querySelector("time").textContent = new Intl.DateTimeFormat("zh-CN", {
    hour: "2-digit",
    minute: "2-digit",
  }).format(new Date());
  node.classList.add("streaming");
  elements.conversation.append(node);
  const record = { node, text: "" };
  state.messageNodes.set(messageId, record);
  scrollToBottom();
  return record;
}

function appendDelta(messageId, author, text) {
  const record = createMessage(messageId, author);
  record.text += text;
  record.node.querySelector(".message-content").innerHTML = renderMarkdown(record.text);
  scrollToBottom();
}

function completeMessage(messageId, author, text) {
  const record = createMessage(messageId, author);
  record.text = text || record.text;
  record.node.classList.remove("streaming");
  record.node.querySelector(".message-content").innerHTML = renderMarkdown(record.text);
  scrollToBottom();
}

function addToolEvent(author, toolName, args) {
  hideWelcome();
  const node = document.createElement("div");
  node.className = "tool-event";
  const formatted = typeof args === "string" ? args : JSON.stringify(args, null, 2);
  node.textContent = `${roleMeta(author).label} 调用 ${toolName || "tool"}  ·  ${formatted || "{}"}`;
  elements.conversation.append(node);
  scrollToBottom();
}

function addError(message) {
  hideWelcome();
  const node = document.createElement("div");
  node.className = "error-card";
  node.textContent = message || "执行失败，请检查服务端日志。";
  elements.conversation.append(node);
  scrollToBottom();
}

function showApproval(event) {
  state.pendingApproval = event;
  hideWelcome();

  const card = document.createElement("section");
  card.className = "approval-card";
  card.dataset.requestId = event.request_id;
  const argumentsText =
    typeof event.arguments === "string"
      ? event.arguments
      : JSON.stringify(event.arguments, null, 2);

  card.innerHTML = `
    <div class="approval-top">
      <span class="approval-symbol">!</span>
      <div>
        <strong>工程师请求执行代码</strong>
        <p>Monty 将运行受限 Python。请检查后再批准。</p>
      </div>
    </div>
    <pre class="approval-code">${escapeHtml(argumentsText || "{}")}</pre>
    <div class="approval-actions">
      <button class="reject" type="button">拒绝</button>
      <button class="approve" type="button">批准执行</button>
    </div>
  `;

  card.querySelector(".approve").addEventListener("click", () => resolveApproval(card, true));
  card.querySelector(".reject").addEventListener("click", () => resolveApproval(card, false));
  elements.conversation.append(card);
  scrollToBottom();
  setWaiting("等待代码审批");
}

async function resolveApproval(card, approved) {
  if (!state.pendingApproval || state.busy) return;
  const requestId = state.pendingApproval.request_id;

  card.querySelectorAll("button").forEach((button) => {
    button.disabled = true;
  });
  const result = document.createElement("div");
  result.className = "approval-result";
  result.textContent = approved ? "已批准，正在恢复群聊…" : "已拒绝，正在恢复群聊…";
  card.append(result);
  state.pendingApproval = null;
  setBusy(true, "恢复工作流");

  try {
    await consumeStream("/api/chat/resume", {
      session_id: state.sessionId,
      request_id: requestId,
      approved,
    });
  } catch (error) {
    addError(error.message);
    setIdle();
  }
}

function handleEvent(event) {
  switch (event.type) {
    case "session":
      state.sessionId = event.session_id;
      break;
    case "run_started":
      setBusy(true);
      break;
    case "turn_started":
      state.activeParticipant = event.participant;
      elements.liveLabel.textContent = `${event.label} 正在发言`;
      document.querySelectorAll(".role").forEach((node) => {
        node.classList.toggle("active", node.dataset.author === event.participant);
      });
      break;
    case "turn_completed":
      document.querySelectorAll(".role").forEach((node) => node.classList.remove("active"));
      break;
    case "message_delta":
      appendDelta(event.message_id, event.author, event.text);
      break;
    case "message_complete":
      completeMessage(event.message_id, event.author, event.text);
      break;
    case "tool_call":
      addToolEvent(event.author, event.tool_name, event.arguments);
      break;
    case "approval_required":
      showApproval(event);
      break;
    case "approval_resolved": {
      const result = document.querySelector(
        `.approval-card[data-request-id="${CSS.escape(event.request_id)}"] .approval-result`,
      );
      if (result) result.textContent = event.approved ? "已批准。" : "已拒绝。";
      break;
    }
    case "paused":
      setWaiting();
      break;
    case "failed":
      addError(event.error);
      setIdle();
      break;
    case "done":
      setIdle();
      break;
    default:
      break;
  }
}

async function consumeStream(url, body) {
  const response = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    throw new Error(payload.detail || `请求失败：${response.status}`);
  }
  if (!response.body) throw new Error("浏览器不支持流式响应。");

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
    const frames = buffer.split("\n\n");
    buffer = frames.pop() || "";
    for (const frame of frames) {
      const dataLine = frame
        .split("\n")
        .find((line) => line.startsWith("data: "));
      if (!dataLine) continue;
      try {
        handleEvent(JSON.parse(dataLine.slice(6)));
      } catch (error) {
        addError(`无法解析流式响应：${error.message}`);
      }
    }
    if (done) break;
  }
}

async function submitTask(message) {
  if (!message.trim() || state.busy || state.pendingApproval) return;
  hideWelcome();
  completeMessage(
    `user-${crypto.randomUUID()}`,
    "user",
    `**你的任务**\n\n${message.trim()}`,
  );
  elements.prompt.value = "";
  resizePrompt();
  setBusy(true);

  try {
    await consumeStream("/api/chat/stream", {
      session_id: state.sessionId,
      message: message.trim(),
    });
  } catch (error) {
    addError(error.message);
    setIdle();
  }
}

function resizePrompt() {
  elements.prompt.style.height = "auto";
  elements.prompt.style.height = `${Math.min(elements.prompt.scrollHeight, 160)}px`;
}

async function loadMeta() {
  try {
    const [healthResponse, rolesResponse] = await Promise.all([
      fetch("/api/health"),
      fetch("/api/roles"),
    ]);
    const health = await healthResponse.json();
    const roles = await rolesResponse.json();

    elements.connection.classList.add("connected");
    elements.connection.querySelector("span").textContent = health.configured
      ? `${health.provider} · ${health.model}`
      : "需要配置";
    if (!health.configured) {
      elements.connection.classList.add("error");
      elements.setupBanner.classList.remove("hidden");
    }

    elements.memberCount.textContent = `${roles.length} agents`;
    elements.roleList.innerHTML = roles
      .map((role) => {
        const meta = roleMeta(role.name);
        return `
          <div class="role" data-author="${escapeHtml(role.name)}">
            <span class="role-avatar">${meta.initials}</span>
            <div>
              <strong>${escapeHtml(role.label)}</strong>
              <small title="${escapeHtml(role.description)}">${escapeHtml(role.description)}</small>
            </div>
          </div>
        `;
      })
      .join("");
  } catch (error) {
    elements.connection.classList.add("error");
    elements.connection.querySelector("span").textContent = "服务不可用";
  }
}

elements.composer.addEventListener("submit", (event) => {
  event.preventDefault();
  submitTask(elements.prompt.value);
});

elements.prompt.addEventListener("input", resizePrompt);
elements.prompt.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    submitTask(elements.prompt.value);
  }
});

document.querySelectorAll("[data-prompt]").forEach((button) => {
  button.addEventListener("click", () => {
    elements.prompt.value = button.dataset.prompt;
    resizePrompt();
    elements.prompt.focus();
  });
});

loadMeta();
