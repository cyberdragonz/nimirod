// OpenAI-compatible proxy for NVIDIA NIM (Cloudflare Workers)

const SHOW_REASONING = true;
const ENABLE_THINKING_MODE = false;
const KEEPALIVE_MS = 15000;

const CORS = {
  'Access-Control-Allow-Origin': '*',
  'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
  'Access-Control-Allow-Headers': '*'
};

const json = (data, status = 200) =>
  Response.json(data, { status, headers: CORS });

function config(env) {
  return {
    base: env.NIM_API_BASE || 'https://integrate.api.nvidia.com/v1',
    min: parseInt(env.MIN_TOKENS, 10) || 32768,
    max: parseInt(env.MAX_TOKENS, 10) || 65536
  };
}

async function upstreamError(res) {
  const text = await res.text();
  let data = text;
  try { data = JSON.parse(text); } catch {}
  const limited = res.status === 429;
  return json({
    error: {
      message: limited
        ? 'NVIDIA NIM rate limit exceeded'
        : data?.error?.message || data?.message || `NIM returned ${res.status}`,
      type: limited ? 'rate_limit_exceeded' : data?.error?.type || 'invalid_request_error',
      code: res.status,
      details: { upstream: data || null, retry_after: res.headers.get('retry-after') }
    }
  }, res.status);
}

function buildResponse(model, data) {
  return {
    id: `chatcmpl-${Date.now()}`,
    object: 'chat.completion',
    created: Math.floor(Date.now() / 1000),
    model,
    choices: (data.choices || []).map(choice => {
      let content = choice.message?.content || '';
      const reasoning = choice.message?.reasoning_content;
      if (SHOW_REASONING && reasoning) {
        content = `<think>\n${reasoning}\n</think>\n\n${content}`;
      }
      return {
        index: choice.index,
        message: { role: choice.message?.role || 'assistant', content },
        finish_reason: choice.finish_reason
      };
    }),
    usage: data.usage || { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 }
  };
}

function streamResponse(upstream) {
  const { readable, writable } = new TransformStream();
  const writer = writable.getWriter();
  const encoder = new TextEncoder();
  const reader = upstream.body.pipeThrough(new TextDecoderStream()).getReader();

  // A failed write means the client disconnected, so stop reading from NIM
  const send = text =>
    writer.write(encoder.encode(text)).catch(() => reader.cancel().catch(() => {}));

  let thinking = false;

  // Returns true once [DONE] is seen
  function processEvent(event) {
    for (const line of event.split('\n')) {
      if (!line.startsWith('data:')) continue;
      const payload = line.slice(5).trim();
      if (!payload) continue;

      if (payload === '[DONE]') {
        if (thinking) {
          send(`data: ${JSON.stringify({ choices: [{ index: 0, delta: { content: '\n</think>\n\n' } }] })}\n\n`);
        }
        send('data: [DONE]\n\n');
        return true;
      }

      try {
        const parsed = JSON.parse(payload);
        const delta = parsed.choices?.[0]?.delta;
        if (delta) {
          let merged = '';
          if (SHOW_REASONING && delta.reasoning_content) {
            if (!thinking) { merged += '<think>\n'; thinking = true; }
            merged += delta.reasoning_content;
          }
          if (delta.content) {
            if (thinking) { merged += '\n</think>\n\n'; thinking = false; }
            merged += delta.content;
          }
          delta.content = merged;
          delete delta.reasoning_content;
        }
        send(`data: ${JSON.stringify(parsed)}\n\n`);
      } catch (err) {
        console.error('Stream parse error:', err.message);
      }
    }
    return false;
  }

  async function pump() {
    const keepAlive = setInterval(() => send(': keepalive\n\n'), KEEPALIVE_MS);
    let buffer = '';
    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer = (buffer + value).replace(/\r\n/g, '\n');
        let i;
        while ((i = buffer.indexOf('\n\n')) !== -1) {
          const event = buffer.slice(0, i);
          buffer = buffer.slice(i + 2);
          if (processEvent(event)) {
            reader.cancel().catch(() => {});
            return;
          }
        }
      }
      if (buffer.trim()) processEvent(buffer);
    } catch (err) {
      console.error('Upstream stream error:', err.message);
    } finally {
      clearInterval(keepAlive);
      writer.close().catch(() => {});
    }
  }

  pump();

  return new Response(readable, {
    headers: {
      ...CORS,
      'Content-Type': 'text/event-stream',
      'Cache-Control': 'no-cache, no-transform'
    }
  });
}

export default {
  async fetch(request, env) {
    if (request.method === 'OPTIONS') {
      return new Response(null, { status: 204, headers: CORS });
    }

    const { pathname } = new URL(request.url);
    const { base, min, max } = config(env);
    const auth = { Authorization: `Bearer ${env.NIM_API_KEY}` };

    try {
      if (request.method === 'GET' && pathname === '/health') {
        return json({
          status: 'ok',
          service: 'OpenAI to NVIDIA NIM Proxy',
          reasoning_display: SHOW_REASONING,
          thinking_mode: ENABLE_THINKING_MODE,
          min_tokens: min,
          max_tokens: max
        });
      }

      if (request.method === 'GET' && pathname === '/v1/models') {
        const res = await fetch(`${base}/models`, { headers: auth });
        return res.ok ? json(await res.json()) : upstreamError(res);
      }

      if (request.method === 'POST' && pathname === '/v1/chat/completions') {
        const body = await request.json();
        const stream = !!body.stream;
        const res = await fetch(`${base}/chat/completions`, {
          method: 'POST',
          headers: { ...auth, 'Content-Type': 'application/json' },
          body: JSON.stringify({
            model: body.model,
            messages: body.messages || [],
            temperature: body.temperature ?? 0.6,
            max_tokens: Math.min(Math.max(Number(body.max_tokens) || 0, min), max),
            stream,
            chat_template_kwargs: { thinking: ENABLE_THINKING_MODE }
          })
        });
        if (!res.ok) return upstreamError(res);
        return stream ? streamResponse(res) : json(buildResponse(body.model, await res.json()));
      }

      return json({ error: { message: `Endpoint ${pathname} not found`, type: 'invalid_request_error', code: 404 } }, 404);
    } catch (err) {
      console.error('Proxy error:', err.message);
      return json({ error: { message: err.message, type: 'internal_error', code: 500 } }, 500);
    }
  }
};
