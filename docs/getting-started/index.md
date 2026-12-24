---
title: Palette SDK
sidebar_position: 1
---

# Palette SDK

Palette SDK is the SiMa.ai software development toolkit for building AI
applications on Modalix. It includes the development environment, runtime
library, model tooling, and DevKit validation workflow. Together, these
components support the full development path: prepare a model, build an
application, and validate the result on Modalix hardware.

Use this overview to understand the main parts of Palette SDK and choose the
right setup, model preparation, or application development path.

![Palette software stack showing the development environment, Library, Model Compiler, LLiMa, and Modalix DevKit](../images/neat-software-stack-animated.svg#gh-light-mode-only)
![Palette software stack showing the development environment, Library, Model Compiler, LLiMa, and Modalix DevKit](../images/neat-software-stack-animated-dark.svg#gh-dark-mode-only)

<div class="overview-section-label">Developer journey</div>

:::tip If you are new to Palette SDK
There are two supported ways to develop applications with Palette SDK:

- **[Use the Palette SDK](/getting-started/dev-environment/)** when you want a more performant development environment,
  especially if you plan to compile models, or cross-compile large scale C++ code.
- **[Develop directly on the DevKit](/getting-started/neat-library/)** when you want fewer moving parts with the development environment, especially when you are not doing model compilation work.

If you choose the SDK path, confirm your host meets the
[host requirements](/getting-started/dev-environment/#host-requirements), then
install the SDK. SDK installation applies compatible defaults, so you only need
the Compatibility reference when you want to pin exact versions, upgrade
components independently, or troubleshoot a version mismatch.

**SDK-only fast path (no DevKit):** install the SDK, then go straight to
[Compile a Model](/compile-a-model/). Configure SDK, DevKit Sync, the Neat
Library, and PyNeat are optional side-trips you can skip until you pair a DevKit.
:::

<div class="overview-section-label">Reading the commands</div>

Command blocks in the setup and application guides are labelled and
colour-coded with the environment they run in, so you never have to guess where
to type them:

| Prompt | Run it |
| --- | --- |
| `host$` | On your own machine, outside the SDK. |
| `sdk$` | Inside the Palette SDK container shell. |
| `devkit$` | On the Modalix DevKit. |
| `pcie-host$` | On the host machine holding the Modalix PCIe card. |

A block labelled with more than one environment, such as `sdk or devkit$`, runs
the same way in either place.

<div class="overview-link-columns">
  <section class="overview-link-panel overview-link-panel-start">
    <h2>Start Here</h2>
    <p>Prepare your host machine, Palette SDK, and DevKit for local development and hardware validation.</p>
    <ul class="overview-link-list">
      <li><a class="overview-link-card" href="/getting-started/dev-environment/"><strong>Palette SDK</strong><span>Use the SDK for a high performance host-based workflow, model compilation, C++ builds, and DevKit validation.</span></a></li>
      <li><a class="overview-link-card" href="/getting-started/neat-library/"><strong>Neat Library</strong><span>Install runtime and PyNeat directly when you want fewer moving parts to prototype apps on a DevKit.</span></a></li>
      <li><a class="overview-link-card" href="/getting-started/compatibility/"><strong>Compatibility Guide</strong><span>Reference guide for supported version combinations.</span></a></li>
    </ul>
  </section>

  <section class="overview-link-panel overview-link-panel-model">
    <h2>Model Preparation</h2>
    <p>Turn trained models into deployable artifacts that run on Modalix hardware.</p>
    <ul class="overview-link-list">
      <li><a class="overview-link-card" href="/compile-a-model/"><strong>Compile a Model</strong><span>Compile pretrained ONNX vision models or GenAI models for Modalix.</span></a></li>
      <li><a class="overview-link-card" href="/tools/model-zoo/"><strong>Use a Precompiled Model</strong><span>Start quickly with a ready-to-run model artifact.</span></a></li>
      <li><a class="overview-link-card" href="/genai-llima/"><strong>GenAI with LLiMa</strong><span>Compile, test, and benchmark GenAI models on Modalix.</span></a></li>
    </ul>
  </section>

  <section class="overview-link-panel overview-link-panel-app">
    <h2>Build an App</h2>
    <p>Use the Neat Library to run models and compose production application pipelines.</p>
    <ul class="overview-link-list">
      <li><a class="overview-link-card" href="/develop-apps/hello-neat/minimal/"><strong>Hello Neat!</strong><span>Run your first Neat application and verify the development workflow.</span></a></li>
      <li><a class="overview-link-card" href="/develop-apps/"><strong>Develop Apps</strong><span>Build AI applications with the Neat Library using C++ or PyNeat.</span></a></li>
      <li><a class="overview-link-card" href="/tutorials/"><strong>Tutorials</strong><span>Follow guided examples for real Neat application patterns.</span></a></li>
    </ul>
  </section>

  <section class="overview-link-panel overview-link-panel-reference">
    <h2>Tools &amp; Reference</h2>
    <p>Use supporting tools and reference material when you need more detail.</p>
    <ul class="overview-link-list">
      <li><a class="overview-link-card" href="/tools/"><strong>Tools</strong><span>sima-cli, Model Zoo and Insight.</span></a></li>
      <li><a class="overview-link-card" href="/reference/"><strong>Reference</strong><span>Browse APIs, troubleshooting, environment variables, data formats, and release notes.</span></a></li>
      <li><a class="overview-link-card" href="/reference/troubleshooting/"><strong>Troubleshooting</strong><span>Find fixes for setup, runtime, and pipeline issues.</span></a></li>
    </ul>
  </section>
</div>
