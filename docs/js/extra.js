document.addEventListener("DOMContentLoaded", function() {
    document.querySelectorAll("pre.language-abc code").forEach((el, index) => {
        var abcString = el.textContent.trim();
        var targetId = "abc-music-" + index;
 
        // 建立顯示五線譜的 div
        var abcContainer = document.createElement("div");
        abcContainer.classList.add("abc-container");
        abcContainer.setAttribute("id", targetId);
 
        // 插入在程式區塊之後
        el.parentNode.insertBefore(abcContainer, el.nextSibling);
 
       //  // 建立Playback按鈕
       //  var abcPlayback = document.createElement("button");
       //  abcPlayback.classList.add("md-button", "md-button--primary");
       //  abcPlayback.setAttribute("id", "playButton"+index);
       //  abcPlayback.innerText = "播放";
 
       //  // 把按鈕加在 abcContainer 後面
       //  //  abcContainer.insertAdjacentElement("afterend", abcPlayback);
       //  el.parentNode.insertAdjacentElement("afterend", abcPlayback);
 
        el.style.display = "none";
 
        // 解析 ABC 記譜
        var visualObj = ABCJS.renderAbc(targetId, abcString, {
          responsive: "resize",  // 讓譜自動調整大小
          viewportwidth: 800     // 強制寬度 800px，可根據需要調整
        });
 
       //  abcPlayback.addEventListener("click", function() {
       //    var myContext = new (window.AudioContext || window.webkitAudioContext)();
       //    var synth = new ABCJS.synth.CreateSynth();
 
       //    synth.init({
       //         audioContext: myContext,
       //         visualObj: visualObj[0],
       //         // millisecondsPerMeasure: 500,
       //         // options: { soundFontUrl: "https://paulrosen.github.io/midi-js-soundfonts/abcjs/" }
       //       }).then(function () {
       //         return synth.prime();  // 修正：先準備音訊
       //       }).then(function () {
       //         synth.start();
       //       }).catch(function (error) {
       //         console.log("播放失敗: ", error);
       //       });
       //  });
 
       // 初始化播放相關變數
     var audioContext = new (window.AudioContext || window.webkitAudioContext)();
     var synth = new ABCJS.synth.CreateSynth();
     var isPlaying = false; // 追蹤播放狀態
     
 
     function togglePlayback() {
         if (isPlaying) {
             // 停止播放
             synth.stop();
             isPlaying = false;
             console.log("音樂已停止");
         } else {
             // 初始化播放
             synth.init({
                 audioContext: audioContext,
                 visualObj: visualObj[0],
                 // millisecondsPerMeasure: 500
             }).then(function () {
                 return synth.prime();
             }).then(function () {
                 synth.start();
                 isPlaying = true;
                 console.log("音樂開始播放");
             }).catch(function (error) {
                 console.log("播放失敗: ", error);
             });
         }
     }
 
     // 點擊樂譜時切換播放/停止
     abcContainer.addEventListener("click", togglePlayback);
 
    
 });
 });

// search.highlight：查詢少於 2 字時會用空正則把每個字元拆開，
// `&quot;` 被拆碎後瀏覽器無法解成引號。拿掉空的 mark 再還原實體。
(function () {
  function decodeEntities(value) {
    return value
      .replace(/&quot;/g, '"')
      .replace(/&#39;/g, "'")
      .replace(/&lt;/g, "<")
      .replace(/&gt;/g, ">")
      .replace(/&amp;/g, "&");
  }

  function unwrapEmptyMarks(root) {
    if (!root) return;
    root.querySelectorAll("mark[data-md-highlight]").forEach(function (mark) {
      if (mark.textContent && mark.textContent.trim()) return;
      if (mark.childNodes.length) {
        mark.replaceWith.apply(mark, Array.from(mark.childNodes));
      } else {
        mark.remove();
      }
    });
  }

  function decodeTextNodes(root) {
    if (!root) return;
    root.normalize();
    var walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    var nodes = [];
    var node;
    while ((node = walker.nextNode())) {
      if (node.nodeValue && node.nodeValue.indexOf("&") !== -1) {
        nodes.push(node);
      }
    }
    for (var i = 0; i < nodes.length; i++) {
      nodes[i].nodeValue = decodeEntities(nodes[i].nodeValue);
    }
  }

  function fixHighlightedContent() {
    var root = document.querySelector(".md-content");
    unwrapEmptyMarks(root);
    decodeTextNodes(root);
  }

  function scheduleFix() {
    try {
      if (!new URL(location.href).searchParams.has("h")) return;
    } catch (err) {
      return;
    }
    requestAnimationFrame(function () {
      fixHighlightedContent();
      setTimeout(fixHighlightedContent, 50);
    });
  }

  document.addEventListener("DOMContentLoaded", scheduleFix);
  window.addEventListener("popstate", scheduleFix);
  if (typeof document$ !== "undefined" && document$.subscribe) {
    document$.subscribe(scheduleFix);
  }
})();
