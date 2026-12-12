import { app } from "../../scripts/app.js";
import { ComfyWidgets } from "../../scripts/widgets.js";

// Display VLM inspection summary directly on the PixloopVLMInspector node card.
app.registerExtension({
  name: "pixloop.VLMInspectorDisplay",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== "PixloopVLMInspector") {
      return;
    }

    const onExecuted = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (message) {
      onExecuted?.apply(this, arguments);
      if (!message || !Array.isArray(message.text) || message.text.length === 0) {
        return;
      }

      const reportText = message.text.join("\n");
      let widget = this.widgets?.find((w) => w.name === "pixloop_report_view");
      if (!widget) {
        widget = ComfyWidgets["STRING"](
          this,
          "pixloop_report_view",
          ["STRING", { multiline: true }],
          app
        ).widget;
        if (widget.inputEl) {
          widget.inputEl.readOnly = true;
          widget.inputEl.style.opacity = "0.9";
          widget.inputEl.style.fontSize = "12px";
        }
      }
      widget.value = reportText;
      this.onResize?.(this.size);
    };
  },
});
