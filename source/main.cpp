#include <cstdint>
#include <climits>

#include <iostream>
#include <cstdio>

static void logStep(const char* msg) {
	if (FILE* f = std::fopen("trace.log", "a")) {
		std::fprintf(f, "%s\n", msg);
		std::fclose(f);
	}
}

#include <cstdlib>

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include <imgui.h>
#include <backends/imgui_impl_vulkan.h>
#include <backends/imgui_impl_glfw.h>

#include "graphics_internal.hpp"
#include "application.hpp"

namespace {

constexpr int32_t default_window_width = 1280;
constexpr int32_t default_window_height = 720;

constexpr char default_window_title[] = "Vulkan Starter App";

GLFWwindow* glfw_window;

} // namespace

int main() {
	_putenv("VK_LOADER_DRIVERS_DISABLE=*dzn*");
	_putenv("VK_LOADER_LAYERS_DISABLE=~implicit~");

	int status = EXIT_SUCCESS;

	if (!glfwInit()) {
		std::cerr << "Failed to initialize GLFW\n";
		return EXIT_FAILURE;
	}

	glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);

	glfw_window = glfwCreateWindow(default_window_width, default_window_height,
	                               default_window_title, nullptr, nullptr);
	if (glfw_window == nullptr) {
		status = EXIT_FAILURE;
		goto err_null_window;
	}

	glfwSetFramebufferSizeCallback(glfw_window, [](GLFWwindow*, int width, int height){
		if (width == 0 || height == 0) {
			return;
		}

		graphics::internal::resize(width, height);
	});

	if (ImGui::CreateContext() == nullptr) {
		std::cerr << "Failed to create ImGUI context\n";
		status = EXIT_FAILURE;
		goto err_imgui_init;
	}

	if (!ImGui_ImplGlfw_InitForVulkan(glfw_window, true)) {
		std::cerr << "Failed to initialize ImGUI GLFW backend for Vulkan renderer\n";
		status = EXIT_FAILURE;
		goto err_imgui_glfw_init;
	}


	if (FILE* f = std::fopen("trace.log", "w")) std::fclose(f);
	
	logStep("[1] Before graphics::internal::initialize");
	if (!graphics::internal::initialize(glfw_window)) {
		logStep("[ERR] graphics::internal::initialize returned false");
		status = EXIT_FAILURE;
		goto err_graphics_init;
	}

	logStep("[2] Before application::initialize");
	if (!application::initialize()) {
		logStep("[ERR] application::initialize returned false");
		status = EXIT_FAILURE;
		goto err_application_init;
	}

	logStep("[3] Entering main loop");
	while (!glfwWindowShouldClose(glfw_window)) {
		const double time = glfwGetTime();

		logStep("[4] Frame: NewFrame + Render");
		glfwPollEvents();
		ImGui_ImplVulkan_NewFrame();
		ImGui_ImplGlfw_NewFrame();

		ImGui::NewFrame();
			application::update(time, glfw_window);
		ImGui::Render();

		logStep("[5] Frame: prepare");
		graphics::internal::FrameData fd = graphics::internal::prepare();
		logStep("[6] Frame: application::render");
		application::render(fd);
		logStep("[7] Frame: submitAndPresent");
		graphics::internal::submitAndPresent();
		logStep("[8] Frame: done");
	}
	logStep("[9] Clean exit");
	application::shutdown();
err_application_init:
	graphics::internal::shutdown();
err_graphics_init:
	ImGui_ImplGlfw_Shutdown();
err_imgui_glfw_init:
	ImGui::DestroyContext();
err_imgui_init:
	glfwDestroyWindow(glfw_window);
err_null_window:
	glfwTerminate();

	return 0;
}