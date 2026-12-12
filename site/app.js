(function () {
  "use strict";
  var cfg = window.GRK_CONFIG || { API_URL: "", TIMEOUT_MS: 45000 };
  var $ = function (id) { return document.getElementById(id); };
  var chips = $("chips"), result = $("result");

  function el(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    return n;
  }

  // item: {question, answer, abstained, confidence, reasons, latency_s, citations[], answerable_in_corpus?}
  function render(item) {
    result.hidden = false;
    result.replaceChildren();
    result.appendChild(el("p", "q", item.question));

    var badge = el("span", "badge" + (item.abstained ? " no" : ""), item.abstained ? "NEEDS HUMAN REVIEW" : "GROUNDED");
    result.appendChild(badge);

    var pct = Math.round((item.confidence || 0) * 100);
    var conf = el("div", "conf");
    conf.appendChild(el("span", "", "Confidence " + pct + "%"));
    var bar = el("div", "bar" + (item.abstained ? " no" : ""));
    var fill = document.createElement("i");
    fill.style.width = pct + "%";
    bar.appendChild(fill);
    conf.appendChild(bar);
    if (typeof item.latency_s === "number") conf.appendChild(el("span", "", item.latency_s.toFixed(1) + " s"));
    result.appendChild(conf);

    if (item.abstained) {
      var box = el("div", "review");
      box.appendChild(el("b", "", "Not enough evidence, needs human review"));
      box.appendChild(el("span", "", "The answer was withheld instead of guessed. The closest passages are below for the reviewer."));
      if (item.reasons && item.reasons.length) box.appendChild(el("small", "", item.reasons.join("; ")));
      if (item.answerable_in_corpus === true) {
        box.appendChild(el("small", "", "Note: the documents do contain this answer, so this is a false abstain (the cautious kind of error)."));
      } else if (item.answerable_in_corpus === false) {
        box.appendChild(el("small", "", "Correct: the documents do not contain this answer."));
      }
      result.appendChild(box);
    } else {
      result.appendChild(el("p", "answer", item.answer));
    }

    result.appendChild(el("p", "small", item.abstained ? "Closest evidence" : "Sources (tap to expand)"));
    (item.citations || []).forEach(function (c, i) {
      var d = document.createElement("details");
      if (item.abstained === false && i === 0) d.open = false;
      var s = document.createElement("summary");
      s.textContent = "[" + (c.n || i + 1) + "] " + c.source + " · " + c.locator;
      d.appendChild(s);
      d.appendChild(el("p", "", "“" + c.snippet + "”"));
      result.appendChild(d);
    });
  }

  function fail(msg) {
    result.hidden = false;
    result.replaceChildren(el("p", "q", msg));
  }

  fetch("demo.json", { cache: "no-cache" }).then(function (r) { return r.json(); }).then(function (demo) {
    demo.items.forEach(function (item, i) {
      var b = el("button", "chip");
      b.type = "button";
      b.setAttribute("aria-pressed", "false");
      var dot = el("span", "dot" + (item.abstained ? " no" : ""));
      dot.setAttribute("aria-hidden", "true");
      b.appendChild(dot);
      b.appendChild(el("span", "", item.question));
      b.addEventListener("click", function () {
        Array.prototype.forEach.call(chips.children, function (c) { c.setAttribute("aria-pressed", "false"); });
        b.setAttribute("aria-pressed", "true");
        render(item);
        result.scrollIntoView({ behavior: "smooth", block: "nearest" });
      });
      chips.appendChild(b);
    });
    var m = demo.models;
    $("meta").textContent = "Recorded " + demo.generated_utc.slice(0, 10) + " on " + demo.hardware + ". Generator " +
      m.generator + ", embeddings " + m.embedder + ", reranker " + m.reranker + ", NLI " + m.nli +
      ". Abstain threshold " + demo.threshold + ". Code version " + demo.git_sha.slice(0, 7) + ".";
  }).catch(function () { fail("Could not load the recorded demo."); });

  fetch("metrics.json", { cache: "no-cache" }).then(function (r) { return r.json(); }).then(function (rows) {
    var box = $("metrics");
    rows.forEach(function (r) {
      var d = el("div", "metric");
      d.appendChild(el("b", "", r.value));
      d.appendChild(el("span", "", r.label));
      box.appendChild(d);
    });
  });

  // ---- optional live mode ----
  if (cfg.API_URL) {
    $("live").hidden = false;
    $("liveform").addEventListener("submit", function (e) {
      e.preventDefault();
      var q = $("liveq").value.trim();
      if (!q) return;
      var ctl = new AbortController();
      var timer = setTimeout(function () { ctl.abort(); }, cfg.TIMEOUT_MS || 45000);
      fail("Thinking… (a free CPU server can take several seconds)");
      fetch(cfg.API_URL.replace(/\/$/, "") + "/ask", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: q }), signal: ctl.signal
      }).then(function (r) {
        if (!r.ok) throw new Error("HTTP " + r.status);
        return r.json();
      }).then(function (a) {
        var ask = (a.trace && a.trace.spans || []).filter(function (s) { return s.name === "ask"; })[0];
        render({ question: q, answer: a.answer, abstained: a.abstained, confidence: a.confidence,
                 reasons: a.reasons, citations: a.citations, latency_s: ask ? ask.ms / 1000 : undefined });
      }).catch(function () {
        fail("The live server did not answer in time. The recorded examples above still work.");
      }).finally(function () { clearTimeout(timer); });
    });
  }
})();
