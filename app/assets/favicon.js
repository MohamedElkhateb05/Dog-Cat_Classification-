(() => {
  const motion = window.matchMedia("(prefers-reduced-motion: reduce)");
  const icon = document.createElement("link");
  icon.rel = "icon";
  icon.type = "image/gif";
  icon.href = "/assets/typing-cat.gif";
  function update() {
    if (motion.matches) icon.remove();
    else document.head.appendChild(icon);
  }
  motion.addEventListener("change", update);
  update();
})();
