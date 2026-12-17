#include "application.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>
#include <imgui.h>

namespace application {

namespace {

constexpr float pi = 3.14159265358979323846f;

struct Mat4 {
	float value[16]{};
};

struct Vec4 {
	float x = 0.0f, y = 0.0f, z = 0.0f, w = 0.0f;
};

struct Vertex {
	float position[3];
	float normal[3];
};

struct Buffer {
	VkBuffer buffer = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
};

struct UniformBufferObject {
	Mat4 mvp;
	Mat4 model;
	Vec4 lightDirection;
	Vec4 lightColorIntensity;
	Vec4 ambientMaterial;
	Vec4 diffuseMaterial;
	Vec4 specularShininess;
	Vec4 cameraPosition;
};

struct Settings {
	float cameraX = 0.0f, cameraY = 0.0f, cameraZ = 4.0f;
	float yaw = 0.0f, pitch = 0.0f, fov = 60.0f;
	float lightX = -0.5f, lightY = -1.0f, lightZ = -0.5f;
	float lightR = 1.0f, lightG = 0.95f, lightB = 0.85f, lightIntensity = 1.0f;
	float ambientR = 0.06f, ambientG = 0.07f, ambientB = 0.10f;
	float diffuseR = 0.35f, diffuseG = 0.55f, diffuseB = 0.95f;
	float specularR = 1.0f, specularG = 1.0f, specularB = 1.0f, shininess = 32.0f;
} settings;

VkDescriptorSetLayout descriptor_set_layout = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;

Buffer vertex_buffer;
Buffer index_buffer;
Buffer uniform_buffer;
uint32_t index_count = 0;
bool mouse_look_active = false;
bool have_previous_mouse_position = false;
double previous_mouse_x = 0.0;
double previous_mouse_y = 0.0;
double previous_update_time = 0.0;

void processCameraInput(GLFWwindow* window, double time) {
	ImGuiIO& io = ImGui::GetIO();
	const bool wants_mouse_look =
		glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS && !io.WantCaptureMouse;
	if (wants_mouse_look != mouse_look_active) {
		mouse_look_active = wants_mouse_look;
		have_previous_mouse_position = false;
		glfwSetInputMode(window, GLFW_CURSOR,
		                 mouse_look_active ? GLFW_CURSOR_DISABLED : GLFW_CURSOR_NORMAL);
		if (mouse_look_active) {
			io.ConfigFlags |= ImGuiConfigFlags_NoMouseCursorChange;
		} else {
			io.ConfigFlags &= ~ImGuiConfigFlags_NoMouseCursorChange;
		}
	}

	const double delta_time = std::clamp(time - previous_update_time, 0.0, 0.1);
	previous_update_time = time;

	if (mouse_look_active) {
		double mouse_x = 0.0;
		double mouse_y = 0.0;
		glfwGetCursorPos(window, &mouse_x, &mouse_y);
		if (have_previous_mouse_position) {
			constexpr float mouse_sensitivity = 0.12f;
			settings.yaw = std::remainder(settings.yaw -
				static_cast<float>(mouse_x - previous_mouse_x) * mouse_sensitivity, 360.0f);
			settings.pitch = std::clamp(settings.pitch -
				static_cast<float>(mouse_y - previous_mouse_y) * mouse_sensitivity, -89.0f, 89.0f);
		}
		previous_mouse_x = mouse_x;
		previous_mouse_y = mouse_y;
		have_previous_mouse_position = true;
	}

	if (io.WantCaptureKeyboard || io.WantCaptureMouse) {
		return;
	}

	const float yaw = settings.yaw * pi / 180.0f;
	float forward = 0.0f;
	float right = 0.0f;
	float vertical = 0.0f;
	forward += glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS ? 1.0f : 0.0f;
	forward -= glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS ? 1.0f : 0.0f;
	right += glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS ? 1.0f : 0.0f;
	right -= glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS ? 1.0f : 0.0f;
	vertical += glfwGetKey(window, GLFW_KEY_SPACE) == GLFW_PRESS ? 1.0f : 0.0f;
	vertical -= glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS ? 1.0f : 0.0f;

	const float movement_length = std::sqrt(forward * forward + right * right + vertical * vertical);
	if (movement_length == 0.0f) {
		return;
	}

	constexpr float movement_speed = 3.0f;
	const float movement = movement_speed * static_cast<float>(delta_time) / movement_length;
	settings.cameraX += (-std::sin(yaw) * forward + std::cos(yaw) * right) * movement;
	settings.cameraZ += (-std::cos(yaw) * forward - std::sin(yaw) * right) * movement;
	settings.cameraY += vertical * movement;
}

Mat4 identity() {
	Mat4 result{};
	result.value[0] = 1.0f;
	result.value[5] = 1.0f;
	result.value[10] = 1.0f;
	result.value[15] = 1.0f;
	return result;
}

Mat4 multiply(const Mat4& left, const Mat4& right) {
	Mat4 result{};
	for (int column = 0; column < 4; ++column) {
		for (int row = 0; row < 4; ++row) {
			for (int element = 0; element < 4; ++element) {
				result.value[column * 4 + row] +=
					left.value[element * 4 + row] * right.value[column * 4 + element];
			}
		}
	}
	return result;
}

Mat4 translation(float x, float y, float z) {
	Mat4 result = identity();
	result.value[12] = x;
	result.value[13] = y;
	result.value[14] = z;
	return result;
}

Mat4 rotationX(float angle) {
	Mat4 result = identity();
	const float cosine = std::cos(angle);
	const float sine = std::sin(angle);
	result.value[5] = cosine;
	result.value[6] = sine;
	result.value[9] = -sine;
	result.value[10] = cosine;
	return result;
}

Mat4 rotationY(float angle) {
	Mat4 result = identity();
	const float cosine = std::cos(angle);
	const float sine = std::sin(angle);
	result.value[0] = cosine;
	result.value[2] = -sine;
	result.value[8] = sine;
	result.value[10] = cosine;
	return result;
}

Mat4 perspective(float vertical_fov, float aspect, float near_plane, float far_plane) {
	Mat4 result{};
	const float scale = 1.0f / std::tan(vertical_fov * 0.5f);
	result.value[0] = scale / aspect;
	result.value[5] = -scale;
	result.value[10] = far_plane / (near_plane - far_plane);
	result.value[11] = -1.0f;
	result.value[14] = (far_plane * near_plane) / (near_plane - far_plane);
	return result;
}

bool readShader(const char* path, std::vector<uint32_t>& code) {
	std::ifstream file(path, std::ios::binary | std::ios::ate);
	if (!file) {
		return false;
	}

	const std::streamsize byte_count = file.tellg();
	if (byte_count <= 0 || byte_count % sizeof(uint32_t) != 0) {
		return false;
	}

	code.resize(static_cast<size_t>(byte_count) / sizeof(uint32_t));
	file.seekg(0);
	return file.read(reinterpret_cast<char*>(code.data()), byte_count).good();
}

bool createShaderModule(const std::vector<uint32_t>& code, VkShaderModule& module) {
	const VkShaderModuleCreateInfo create_info = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = code.size() * sizeof(uint32_t),
		.pCode = code.data(),
	};
	return vkCreateShaderModule(graphics::internal::context.device, &create_info,
		                        nullptr, &module) == VK_SUCCESS;
}

bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, const void* data, Buffer& result) {
	const VkBufferCreateInfo buffer_info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};
	const VmaAllocationCreateInfo allocation_info = {
		.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
		.usage = VMA_MEMORY_USAGE_AUTO,
	};

	if (vmaCreateBuffer(graphics::internal::context.allocator, &buffer_info, &allocation_info,
	                    &result.buffer, &result.allocation, nullptr) != VK_SUCCESS) {
		return false;
	}

	if (data != nullptr) {
		void* mapped_data = nullptr;
		if (vmaMapMemory(graphics::internal::context.allocator, result.allocation,
		                &mapped_data) != VK_SUCCESS) {
			return false;
		}
		std::memcpy(mapped_data, data, static_cast<size_t>(size));
		vmaUnmapMemory(graphics::internal::context.allocator, result.allocation);
	}
	return true;
}

void destroyBuffer(Buffer& buffer) {
	if (buffer.buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(graphics::internal::context.allocator, buffer.buffer, buffer.allocation);
		buffer = {};
	}
}

void updateUniformBuffer(double time) {
	const auto& context = graphics::internal::context;
	const float aspect = static_cast<float>(context.swapchain_extent.width) /
	                    static_cast<float>(context.swapchain_extent.height);
	const Mat4 model = multiply(rotationY(static_cast<float>(time) * 0.35f),
	                            rotationX(static_cast<float>(time) * 0.18f));
	const float yaw = settings.yaw * pi / 180.0f;
	const float pitch = settings.pitch * pi / 180.0f;
	const Mat4 view = multiply(rotationX(-pitch), multiply(rotationY(-yaw),
	                              translation(-settings.cameraX, -settings.cameraY, -settings.cameraZ)));
	const Mat4 projection = perspective(settings.fov * pi / 180.0f, aspect, 0.1f, 100.0f);
	UniformBufferObject uniform_data{};
	uniform_data.mvp = multiply(projection, multiply(view, model));
	uniform_data.model = model;
	uniform_data.lightDirection = {settings.lightX, settings.lightY, settings.lightZ, 0.0f};
	uniform_data.lightColorIntensity = {settings.lightR, settings.lightG, settings.lightB, settings.lightIntensity};
	uniform_data.ambientMaterial = {settings.ambientR, settings.ambientG, settings.ambientB, 0.0f};
	uniform_data.diffuseMaterial = {settings.diffuseR, settings.diffuseG, settings.diffuseB, 0.0f};
	uniform_data.specularShininess = {settings.specularR, settings.specularG, settings.specularB, settings.shininess};
	uniform_data.cameraPosition = {settings.cameraX, settings.cameraY, settings.cameraZ, 1.0f};

	void* mapped_data = nullptr;
	if (vmaMapMemory(context.allocator, uniform_buffer.allocation, &mapped_data) == VK_SUCCESS) {
		std::memcpy(mapped_data, &uniform_data, sizeof(uniform_data));
		vmaUnmapMemory(context.allocator, uniform_buffer.allocation);
	}
}

} // namespace

bool initialize() {
	const auto& context = graphics::internal::context;

	constexpr float phi = 1.61803398875f;
	const std::array<float, 36> positions = {
		-1.0f, phi, 0.0f,  1.0f, phi, 0.0f,  -1.0f, -phi, 0.0f,  1.0f, -phi, 0.0f,
		0.0f, -1.0f, phi,  0.0f, 1.0f, phi,  0.0f, -1.0f, -phi,  0.0f, 1.0f, -phi,
		phi, 0.0f, -1.0f,  phi, 0.0f, 1.0f,  -phi, 0.0f, -1.0f,  -phi, 0.0f, 1.0f,
	};
	std::array<Vertex, 12> vertices{};
	for (size_t vertex_index = 0; vertex_index < vertices.size(); ++vertex_index) {
		const float x = positions[vertex_index * 3];
		const float y = positions[vertex_index * 3 + 1];
		const float z = positions[vertex_index * 3 + 2];
		const float length = std::sqrt(x * x + y * y + z * z);
		vertices[vertex_index] = { { x, y, z }, { x / length, y / length, z / length } };
	}
	constexpr std::array<uint16_t, 60> indices = {
		0, 11, 5,  0, 5, 1,  0, 1, 7,  0, 7, 10,  0, 10, 11,
		1, 5, 9,  5, 11, 4,  11, 10, 2,  10, 7, 6,  7, 1, 8,
		3, 9, 4,  3, 4, 2,  3, 2, 6,  3, 6, 8,  3, 8, 9,
		4, 9, 5,  2, 4, 11,  6, 2, 10,  8, 6, 7,  9, 8, 1,
	};
	index_count = static_cast<uint32_t>(indices.size());

	if (!createBuffer(sizeof(vertices), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertices.data(), vertex_buffer) ||
	    !createBuffer(sizeof(indices), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, indices.data(), index_buffer) ||
	    !createBuffer(sizeof(UniformBufferObject), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, nullptr, uniform_buffer)) {
		return false;
	}

	const VkDescriptorSetLayoutBinding uniform_binding = {
		.binding = 0,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.descriptorCount = 1,
		.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
	};
	const VkDescriptorSetLayoutCreateInfo descriptor_layout_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 1,
		.pBindings = &uniform_binding,
	};
	if (vkCreateDescriptorSetLayout(context.device, &descriptor_layout_info, nullptr,
		                            &descriptor_set_layout) != VK_SUCCESS) {
		return false;
	}

	const VkDescriptorPoolSize pool_size = {
		.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.descriptorCount = 1,
	};
	const VkDescriptorPoolCreateInfo pool_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = 1,
		.poolSizeCount = 1,
		.pPoolSizes = &pool_size,
	};
	if (vkCreateDescriptorPool(context.device, &pool_info, nullptr, &descriptor_pool) != VK_SUCCESS) {
		return false;
	}

	const VkDescriptorSetAllocateInfo allocate_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptor_pool,
		.descriptorSetCount = 1,
		.pSetLayouts = &descriptor_set_layout,
	};
	if (vkAllocateDescriptorSets(context.device, &allocate_info, &descriptor_set) != VK_SUCCESS) {
		return false;
	}

	const VkDescriptorBufferInfo uniform_info = {
		.buffer = uniform_buffer.buffer,
		.offset = 0,
		.range = sizeof(UniformBufferObject),
	};
	const VkWriteDescriptorSet descriptor_write = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = descriptor_set,
		.dstBinding = 0,
		.descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.pBufferInfo = &uniform_info,
	};
	vkUpdateDescriptorSets(context.device, 1, &descriptor_write, 0, nullptr);

	std::vector<uint32_t> vertex_code;
	std::vector<uint32_t> fragment_code;
	if (!readShader("shaders/icosahedron.vert.spv", vertex_code) ||
	    !readShader("shaders/icosahedron.frag.spv", fragment_code)) {
		std::cerr << "Failed to read compiled icosahedron shaders\n";
		return false;
	}
	VkShaderModule vertex_shader = VK_NULL_HANDLE;
	VkShaderModule fragment_shader = VK_NULL_HANDLE;
	if (!createShaderModule(vertex_code, vertex_shader) ||
	    !createShaderModule(fragment_code, fragment_shader)) {
		return false;
	}

	const VkPipelineLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 1,
		.pSetLayouts = &descriptor_set_layout,
	};
	if (vkCreatePipelineLayout(context.device, &layout_info, nullptr, &pipeline_layout) != VK_SUCCESS) {
		return false;
	}

	const VkPipelineShaderStageCreateInfo shader_stages[] = {
		{ .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		  .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vertex_shader, .pName = "main" },
		{ .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		  .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fragment_shader, .pName = "main" },
	};
	const VkVertexInputBindingDescription vertex_binding = {
		.binding = 0,
		.stride = sizeof(Vertex),
		.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
	};
	const VkVertexInputAttributeDescription vertex_attributes[] = {
		{ .location = 0, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT,
		  .offset = offsetof(Vertex, position) },
		{ .location = 1, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT,
		  .offset = offsetof(Vertex, normal) },
	};
	const VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &vertex_binding,
		.vertexAttributeDescriptionCount = 2,
		.pVertexAttributeDescriptions = vertex_attributes,
	};
	const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	};
	const VkPipelineViewportStateCreateInfo viewport_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1,
	};
	const VkPipelineRasterizationStateCreateInfo rasterization = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_NONE,
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
		.lineWidth = 1.0f,
	};
	const VkPipelineMultisampleStateCreateInfo multisampling = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};
	const VkPipelineDepthStencilStateCreateInfo depth_stencil = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS,
	};
	const VkPipelineColorBlendAttachmentState color_blend_attachment = {
		.blendEnable = VK_FALSE,
		.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
		                  VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
	};
	const VkPipelineColorBlendStateCreateInfo color_blend = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = 1,
		.pAttachments = &color_blend_attachment,
	};
	const VkDynamicState dynamic_states[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
	const VkPipelineDynamicStateCreateInfo dynamic_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = 2,
		.pDynamicStates = dynamic_states,
	};
	const VkGraphicsPipelineCreateInfo pipeline_info = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.stageCount = 2,
		.pStages = shader_stages,
		.pVertexInputState = &vertex_input,
		.pInputAssemblyState = &input_assembly,
		.pViewportState = &viewport_state,
		.pRasterizationState = &rasterization,
		.pMultisampleState = &multisampling,
		.pDepthStencilState = &depth_stencil,
		.pColorBlendState = &color_blend,
		.pDynamicState = &dynamic_state,
		.layout = pipeline_layout,
		.renderPass = context.render_pass,
		.subpass = 0,
	};
	const VkResult pipeline_result = vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1,
	                                                            &pipeline_info, nullptr, &pipeline);
	vkDestroyShaderModule(context.device, fragment_shader, nullptr);
	vkDestroyShaderModule(context.device, vertex_shader, nullptr);
	return pipeline_result == VK_SUCCESS;
}

void shutdown() {
	auto& context = graphics::internal::context;
	vkQueueWaitIdle(context.graphics_queue);
	vkDestroyPipeline(context.device, pipeline, nullptr);
	vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
	vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
	vkDestroyDescriptorSetLayout(context.device, descriptor_set_layout, nullptr);
	destroyBuffer(uniform_buffer);
	destroyBuffer(index_buffer);
	destroyBuffer(vertex_buffer);
}

void update(double time, GLFWwindow* window) {
	processCameraInput(window, time);
	ImGui::Begin("Camera and lighting");
	ImGui::Text("Regular icosahedron | 12 vertices, 20 triangles");
	ImGui::Text("Move: WASD / Space / Left Shift | Look: hold right mouse button");
	if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::DragFloat3("Position", &settings.cameraX, 0.03f);
		ImGui::SliderFloat("Yaw", &settings.yaw, -180.0f, 180.0f, "%.1f deg");
		ImGui::SliderFloat("Pitch", &settings.pitch, -89.0f, 89.0f, "%.1f deg");
		ImGui::SliderFloat("Field of view", &settings.fov, 20.0f, 120.0f, "%.1f deg");
	}
	if (ImGui::CollapsingHeader("Directional light", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::DragFloat3("Direction", &settings.lightX, 0.02f);
		ImGui::ColorEdit3("Light color", &settings.lightR);
		ImGui::SliderFloat("Intensity", &settings.lightIntensity, 0.0f, 4.0f);
	}
	if (ImGui::CollapsingHeader("Blinn-Phong material", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::ColorEdit3("Ambient", &settings.ambientR);
		ImGui::ColorEdit3("Diffuse / albedo", &settings.diffuseR);
		ImGui::ColorEdit3("Specular", &settings.specularR);
		ImGui::SliderFloat("Shininess", &settings.shininess, 1.0f, 128.0f);
	}
	ImGui::End();
	updateUniformBuffer(time);
}

void render(const graphics::internal::FrameData& fd) {
	auto& context = graphics::internal::context;

	vkResetCommandBuffer(fd.command_buffer, 0);

	const VkCommandBufferBeginInfo begin_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	vkBeginCommandBuffer(fd.command_buffer, &begin_info);

	const VkClearValue clear_values[] = {
		{ .color = { { 0.1f, 0.1f, 0.15f, 1.0f } } },
		{ .depthStencil = { 1.0f, 0 } },
	};

	const VkRenderPassBeginInfo render_pass_info = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = context.render_pass,
		.framebuffer = fd.framebuffer,
		.renderArea = { .offset = { 0, 0 }, .extent = context.swapchain_extent },
		.clearValueCount = 2,
		.pClearValues = clear_values,
	};

	vkCmdBeginRenderPass(fd.command_buffer, &render_pass_info, VK_SUBPASS_CONTENTS_INLINE);

	const VkViewport viewport = {
		.x = 0.0f,
		.y = 0.0f,
		.width = static_cast<float>(context.swapchain_extent.width),
		.height = static_cast<float>(context.swapchain_extent.height),
		.minDepth = 0.0f,
		.maxDepth = 1.0f,
	};
	const VkRect2D scissor = { .offset = { 0, 0 }, .extent = context.swapchain_extent };
	const VkDeviceSize offset = 0;
	vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
	vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);
	vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
	vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
	                       0, 1, &descriptor_set, 0, nullptr);
	vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vertex_buffer.buffer, &offset);
	vkCmdBindIndexBuffer(fd.command_buffer, index_buffer.buffer, 0, VK_INDEX_TYPE_UINT16);
	vkCmdDrawIndexed(fd.command_buffer, index_count, 1, 0, 0, 0);

	vkCmdEndRenderPass(fd.command_buffer);

	vkEndCommandBuffer(fd.command_buffer);
}
} // namespace application
