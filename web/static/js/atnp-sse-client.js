window.atnpSseClient = (() => {
  function csrfToken() {
    return document.querySelector("#qa-form input[name='csrfmiddlewaretoken']")?.value || "";
  }
  function sameOriginUrl(url) {
    if (new URL(url, window.location.href).origin !== window.location.origin) {
      throw new Error("Cross-origin QA request is not allowed.");
    }
    return url;
  }
  function postHeaders(headers = {}) {
    const token = csrfToken();
    return token ? {...headers, "X-CSRFToken": token} : headers;
  }
  function requestError(status, payload, fallback) {
    const nested = payload && typeof payload.detail === "object" ? payload.detail : payload;
    const code = nested?.code || null;
    const message = nested?.message || payload?.error || (typeof payload?.detail === "string" ? payload.detail : fallback);
    const error = new Error(message);
    error.status = status;
    error.code = code;
    error.retryable = nested?.retryable === true;
    error.resetAt = nested?.reset_at || null;
    return error;
  }
  async function consume(response, onEvent) {
    if (!response.body) throw new Error("浏览器不支持读取流式响应。");
    const reader = response.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    const handle = (block) => {
      if (!block || block.startsWith(":")) return;
      let name = "message"; const lines = [];
      block.replace(/\r\n/g, "\n").split("\n").forEach((line) => {
        if (line.startsWith("event:")) name = line.slice(6).trim();
        if (line.startsWith("data:")) lines.push(line.slice(5).trimStart());
      });
      if (lines.length) onEvent(name, JSON.parse(lines.join("\n")));
    };
    while (true) {
      const {value, done} = await reader.read();
      buffer += decoder.decode(value || new Uint8Array(), {stream: !done}).replace(/\r\n/g, "\n");
      let cut;
      while ((cut = buffer.indexOf("\n\n")) >= 0) { handle(buffer.slice(0, cut)); buffer = buffer.slice(cut + 2); }
      if (done) break;
    }
    if (buffer.trim()) handle(buffer.trim());
  }
  async function ask(options) {
    const apiBase = options.apiBase || "/expert-qa/api";
    const response = await fetch(sameOriginUrl(`${apiBase}/chat/stream`), {
      method: "POST", credentials: "same-origin",
      headers: postHeaders({"Content-Type": "application/json"}), signal: options.signal,
      body: JSON.stringify({
        question: options.question, conversation_id: options.conversationId,
        context_compound: options.contextCompound || null, model: options.model || null,
        validate_claims: null, task_router: true, search_agent: true,
        include_debug: false, max_tokens: 768
      })
    });
    if (!response.ok) { let payload = null; try { payload = await response.json(); } catch (_) {} throw requestError(response.status, payload, `Request failed (HTTP ${response.status}).`); }
    let result = null, streamError = null;
    await consume(response, (event, data) => {
      if (event === "meta") options.onMeta?.(data);
      else if (event === "progress") options.onProgress?.(data);
      else if (event === "result") result = data;
      else if (event === "error") streamError = data;
    });
    if (streamError) throw requestError(streamError.status_code, streamError, "The Expert Q&A service encountered an error.");
    if (!result) throw new Error("服务未返回回答。");
    return result;
  }
  async function cancel(requestId, cancelToken, apiBase = "/expert-qa/api") {
    const response = await fetch(sameOriginUrl(`${apiBase}/chat/${encodeURIComponent(requestId)}/cancel`), {
      method: "POST", credentials: "same-origin",
      headers: postHeaders({"X-Cancel-Token": cancelToken})
    });
    if (!response.ok) { let payload = null; try { payload = await response.json(); } catch (_) {} throw requestError(response.status, payload, `Cancel failed (HTTP ${response.status}).`); }
    return response.json();
  }
  return {ask, cancel};
})();
