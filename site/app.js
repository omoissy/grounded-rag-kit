(function () {
  "use strict";
  var cfg = window.GRK_CONFIG || { API_URL: "", TIMEOUT_MS: 45000 };
  var $ = function (id) { return document.getElementById(id); };
  var chips = $("chips"), result = $("result");
  var prefersReduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  function el(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    return n;
  }

  // ---- Top-level tabs ----
  var tabOsha = $("tab-osha"), tabT2 = $("tab-t2");
  var panelOsha = $("panel-osha"), panelT2 = $("panel-t2");
  function activateTab(which) {
    var isT2 = which === "t2";
    tabOsha.setAttribute("aria-selected", String(!isT2));
    tabT2.setAttribute("aria-selected", String(isT2));
    panelOsha.hidden = isT2;
    panelT2.hidden = !isT2;
  }
  if (tabOsha && tabT2) {
    tabOsha.addEventListener("click", function () { activateTab("osha"); });
    tabT2.addEventListener("click", function () { activateTab("t2"); });
    if (window.location.hash === "#tables") activateTab("t2");
  }

  // ---- OSHA pipeline replay (unchanged behavior) ----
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
    demo.items.forEach(function (item) {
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
        result.scrollIntoView({ behavior: prefersReduced ? "auto" : "smooth", block: "nearest" });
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

  // ---- Financial Tables 6-Arm Benchmark ----
  var ARM_LABELS = {
    bm25: "BM25",
    dense: "Dense (BGE)",
    hybrid: "Hybrid (RRF)",
    hybrid_rerank: "Hybrid + Rerank",
    late_interaction: "Late Int. (MaxSim)",
    vectorless_tree: "Vectorless Tree"
  };

  function pctStr(v) { return (v * 100).toFixed(1) + "%"; }
  function pStr(p) { return p < 0.001 ? "<0.001" : p.toFixed(3); }

  function renderT2(data) {
    var ds = data.dataset, ret = data.retrieval, gen = data.generation_verification || {};
    var arms = Object.keys(ret);

    // KPIs
    var kpiBox = $("t2-kpis");
    kpiBox.replaceChildren();
    var vt = ret.vectorless_tree, dn = ret.dense;
    var kpis = [
      { v: pctStr(vt.table_intact_at_5.mean), l: "Tree Table-Intact@5 (vs " + pctStr(dn.table_intact_at_5.mean) + " dense)" },
      { v: pctStr(vt.recall_at_1.mean), l: "Best Recall@1 (Vectorless Tree)" },
      { v: vt.latency_p50_ms.toFixed(1) + " ms", l: "Tree p50 latency (0 embeddings)" },
      { v: gen.vectorless_tree ? pctStr(gen.vectorless_tree.nli_groundedness_when_answered) : "—", l: "Tree NLI groundedness (DeBERTa)" }
    ];
    kpis.forEach(function (k) {
      var d = el("div", "metric");
      d.appendChild(el("b", "", k.v));
      d.appendChild(el("span", "", k.l));
      kpiBox.appendChild(d);
    });

    // Bar chart + metric pills
    var metricDefs = [
      { key: "table_intact_at_5", label: "Table-Intact@5" },
      { key: "recall_at_1", label: "Recall@1" },
      { key: "recall_at_5", label: "Recall@5" },
      { key: "mrr_at_5", label: "MRR@5" }
    ];
    var pills = $("t2-metric-pills");
    pills.replaceChildren();

    function drawBars(metricKey) {
      var container = $("t2-bars");
      container.replaceChildren();
      var best = Math.max.apply(null, arms.map(function (a) { return ret[a][metricKey].mean; }));
      arms.forEach(function (a) {
        var m = ret[a][metricKey];
        var row = el("div", "bar-row");
        row.appendChild(el("span", "bar-label", ARM_LABELS[a] || a));
        var track = el("div", "bar-track");
        var fill = el("div", "bar-fill" + (Math.abs(m.mean - best) < 1e-4 ? " best" : ""));
        fill.style.width = Math.max(1, m.mean * 100) + "%";
        track.appendChild(fill);
        var ci = el("div", "bar-ci");
        ci.style.left = (m.ci_low * 100) + "%";
        ci.style.width = Math.max(1, (m.ci_high - m.ci_low) * 100) + "%";
        ci.title = "95% CI: [" + pctStr(m.ci_low) + ", " + pctStr(m.ci_high) + "]";
        track.appendChild(ci);
        row.appendChild(track);
        row.appendChild(el("span", "bar-val", pctStr(m.mean)));
        container.appendChild(row);
      });
    }

    metricDefs.forEach(function (md, idx) {
      var b = el("button", "pill", md.label);
      b.type = "button";
      b.setAttribute("aria-pressed", String(idx === 0));
      b.addEventListener("click", function () {
        Array.prototype.forEach.call(pills.children, function (p) { p.setAttribute("aria-pressed", "false"); });
        b.setAttribute("aria-pressed", "true");
        drawBars(md.key);
      });
      pills.appendChild(b);
    });
    drawBars("table_intact_at_5");

    // Metrics table
    var tbody = $("t2-table").querySelector("tbody");
    tbody.replaceChildren();
    arms.forEach(function (a) {
      var m = ret[a];
      var tr = document.createElement("tr");
      tr.appendChild(el("td", "", ARM_LABELS[a] || a));
      tr.appendChild(el("td", "", m.recall_at_1.mean.toFixed(3)));
      tr.appendChild(el("td", "", m.recall_at_5.mean.toFixed(3)));
      tr.appendChild(el("td", "", m.mrr_at_5.mean.toFixed(3)));
      tr.appendChild(el("td", "", m.table_intact_at_5.mean.toFixed(3) + " [" + m.table_intact_at_5.ci_low.toFixed(2) + ", " + m.table_intact_at_5.ci_high.toFixed(2) + "]"));
      tr.appendChild(el("td", "", m.latency_p50_ms.toFixed(1)));
      tbody.appendChild(tr);
    });

    // Generation + NLI + Abstention cards
    var genBox = $("t2-gen-cards");
    genBox.replaceChildren();
    Object.keys(gen).forEach(function (a) {
      var g = gen[a], ab = g.abstention;
      var card = el("div", "gen-card");
      card.appendChild(el("h3", "", ARM_LABELS[a] || a));
      var kv = el("div", "gen-kv");
      [
        ["NLI groundedness", pctStr(g.nli_groundedness_when_answered)],
        ["Numeric grounding", pctStr(g.numeric_grounding_when_answered)],
        ["Numeric acc (answered)", pctStr(g.numeric_accuracy_when_answered) + " (" + g.n_answered + "/" + g.n_answerable + ")"],
        ["Numeric acc (all 30)", pctStr(g.numeric_accuracy_all.mean)],
        ["Abstain P / R", pctStr(ab.abstain_precision) + " / " + pctStr(ab.abstain_recall)],
        ["p50 end-to-end", g.latency_p50_s.toFixed(2) + " s"]
      ].forEach(function (pair) {
        kv.appendChild(el("span", "", pair[0]));
        kv.appendChild(el("b", "", pair[1]));
      });
      card.appendChild(kv);
      genBox.appendChild(card);
    });

    // Paired significance table
    var sigPills = $("t2-sig-pills");
    sigPills.replaceChildren();
    function drawSig(mKey) {
      var stbody = $("t2-sig-table").querySelector("tbody");
      stbody.replaceChildren();
      (data.paired_tests[mKey] || []).forEach(function (r) {
        var tr = document.createElement("tr");
        tr.appendChild(el("td", "", (ARM_LABELS[r.arm_a] || r.arm_a) + " vs " + (ARM_LABELS[r.arm_b] || r.arm_b)));
        var sign = r.diff >= 0 ? "+" : "";
        tr.appendChild(el("td", "", sign + r.diff.toFixed(3) + " [" + r.ci_low.toFixed(3) + ", " + r.ci_high.toFixed(3) + "]"));
        tr.appendChild(el("td", "", r.wins + "/" + r.ties + "/" + r.losses));
        tr.appendChild(el("td", "", pStr(r.p_perm)));
        var tdH = el("td", r.p_perm_holm < 0.05 ? "sig-yes" : "", pStr(r.p_perm_holm));
        tr.appendChild(tdH);
        stbody.appendChild(tr);
      });
    }
    metricDefs.forEach(function (md, idx) {
      var b = el("button", "pill", md.label);
      b.type = "button";
      b.setAttribute("aria-pressed", String(idx === 0));
      b.addEventListener("click", function () {
        Array.prototype.forEach.call(sigPills.children, function (p) { p.setAttribute("aria-pressed", "false"); });
        b.setAttribute("aria-pressed", "true");
        drawSig(md.key);
      });
      sigPills.appendChild(b);
    });
    drawSig("table_intact_at_5");

    // Question-by-question arm inspector
    var qChips = $("t2-q-chips"), qDetail = $("t2-q-detail");
    qChips.replaceChildren();
    function renderInspector(item) {
      qDetail.hidden = false;
      qDetail.replaceChildren();
      qDetail.appendChild(el("p", "q", item.question));
      qDetail.appendChild(el("span", "badge neutral", item.subset));
      qDetail.appendChild(el("span", "badge" + (item.answerable ? "" : " no"), item.answerable ? "ANSWERABLE · gold: " + item.gold_answer : "UNANSWERABLE (gold filing excluded)"));

      var grid = el("div", "arm-compare");
      ["dense", "hybrid_rerank", "vectorless_tree"].forEach(function (a) {
        var ar = item.arms[a];
        if (!ar) return;
        var box = el("div", "arm-box");
        var h4 = document.createElement("h4");
        h4.appendChild(el("span", "", ARM_LABELS[a] || a));
        if (item.answerable) {
          h4.appendChild(el("span", "badge" + (ar.table_intact ? "" : " warn"), ar.table_intact ? "INTACT TABLE" : "BROKEN CHUNK"));
        } else {
          h4.appendChild(el("span", "badge" + (ar.abstained ? "" : " no"), ar.abstained ? "ABSTAINED" : "HALLUCINATED"));
        }
        box.appendChild(h4);

        var verdictText = ar.abstained
          ? "Withheld for review (conf " + Math.round(ar.confidence * 100) + "%)"
          : "Answered (conf " + Math.round(ar.confidence * 100) + "%, NLI " + pctStr(ar.nli_groundedness) + ", num match: " + (ar.numeric_match ? "yes" : "no") + ")";
        box.appendChild(el("p", "small", verdictText));
        box.appendChild(el("p", "", ar.abstained ? (ar.reasons && ar.reasons.length ? ar.reasons.join("; ") : "NOT ENOUGH EVIDENCE") : ar.answer));

        var det = document.createElement("details");
        var sum = document.createElement("summary");
        sum.textContent = "Top retrieved: " + ar.locator;
        det.appendChild(sum);
        det.appendChild(el("pre", "", ar.snippet));
        box.appendChild(det);
        grid.appendChild(box);
      });
      qDetail.appendChild(grid);
    }

    (data.inspector_items || []).forEach(function (item, idx) {
      var b = el("button", "chip");
      b.type = "button";
      b.setAttribute("aria-pressed", String(idx === 0));
      var dot = el("span", "dot" + (item.answerable ? "" : " no"));
      dot.setAttribute("aria-hidden", "true");
      b.appendChild(dot);
      b.appendChild(el("span", "", "[" + item.subset + "] " + item.question));
      b.addEventListener("click", function () {
        Array.prototype.forEach.call(qChips.children, function (c) { c.setAttribute("aria-pressed", "false"); });
        b.setAttribute("aria-pressed", "true");
        renderInspector(item);
        qDetail.scrollIntoView({ behavior: prefersReduced ? "auto" : "smooth", block: "nearest" });
      });
      qChips.appendChild(b);
    });
    if (data.inspector_items && data.inspector_items.length) {
      renderInspector(data.inspector_items[0]);
    }

    $("t2-meta").textContent = "Dataset: " + ds.id + " (" + ds.license + "), seed " + ds.seed +
      ", slice " + ds.slice_hash + " (" + ds.n_corpus_docs + " docs, " + ds.n_chunks + " chunks, " +
      ds.n_tree_leaves + " tree leaves, " + ds.n_answerable_questions + " answerable + " +
      ds.n_unanswerable_questions + " unanswerable questions). Recorded " + data.generated_utc.slice(0, 10) + ".";
  }

  fetch("t2_ragbench.json", { cache: "no-cache" })
    .then(function (r) { return r.json(); })
    .then(renderT2)
    .catch(function () {
      var lead = $("t2-lead");
      if (lead) lead.textContent = "Could not load financial table benchmark data.";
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
