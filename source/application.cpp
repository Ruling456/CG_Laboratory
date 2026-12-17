#include "application.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#include "../stb_image.h"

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
	float uv[2];
};

struct Buffer {
	VkBuffer buffer = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
};

struct UniformBufferObject {
	Mat4 mvp;
	Mat4 model;
	Mat4 lightViewProjection;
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
	float shadowExtent = 5.0f, depthBias = 1.25f;
	float lightR = 1.0f, lightG = 0.95f, lightB = 0.85f, lightIntensity = 1.0f;
	float ambientR = 0.06f, ambientG = 0.07f, ambientB = 0.10f;
	float diffuseR = 0.35f, diffuseG = 0.55f, diffuseB = 0.95f;
	float specularR = 1.0f, specularG = 1.0f, specularB = 1.0f, shininess = 32.0f;
} settings;

VkDescriptorSetLayout descriptor_set_layout = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
VkDescriptorSet floor_descriptor_set = VK_NULL_HANDLE;
VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;
VkPipeline shadow_pipeline = VK_NULL_HANDLE;
constexpr uint32_t shadow_map_size = 2048;
VkImage shadow_image = VK_NULL_HANDLE;
VmaAllocation shadow_allocation = VK_NULL_HANDLE;
VkImageView shadow_view = VK_NULL_HANDLE;
VkSampler shadow_sampler = VK_NULL_HANDLE;
VkDeviceSize uniform_stride = 0;

Buffer vertex_buffer;
Buffer index_buffer;
Buffer uniform_buffer;
Buffer floor_vertex_buffer;
Buffer floor_index_buffer;
VkImage texture_image = VK_NULL_HANDLE;
VmaAllocation texture_allocation = VK_NULL_HANDLE;
VkImageView texture_view = VK_NULL_HANDLE;
VkSampler texture_sampler = VK_NULL_HANDLE;
VkImage floor_texture_image = VK_NULL_HANDLE;
VmaAllocation floor_texture_allocation = VK_NULL_HANDLE;
VkImageView floor_texture_view = VK_NULL_HANDLE;
VkSampler floor_texture_sampler = VK_NULL_HANDLE;
uint32_t index_count = 0;
bool mouse_look_active = false;
bool have_previous_mouse_position = false;
double previous_mouse_x = 0.0;
double previous_mouse_y = 0.0;
double previous_update_time = 0.0;
double current_frame_time = 0.0;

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

struct Vec3 { float x, y, z; };
Vec3 normalize(Vec3 v) {
    const float length = std::sqrt(v.x*v.x + v.y*v.y + v.z*v.z);
    return length > 0.0001f ? Vec3{v.x/length,v.y/length,v.z/length} : Vec3{0.0f,-1.0f,0.0f};
}
float dot(Vec3 a, Vec3 b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
Vec3 cross(Vec3 a, Vec3 b) { return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x}; }
Mat4 lightMatrix() {
    Vec3 direction=normalize({settings.lightX,settings.lightY,settings.lightZ});
    const Vec3 eye={-direction.x*8.0f,-direction.y*8.0f,-direction.z*8.0f};
    const Vec3 up = std::abs(direction.y)>0.99f ? Vec3{0,0,1} : Vec3{0,1,0};
    const Vec3 side=normalize(cross(direction,up));
    const Vec3 real_up=cross(side,direction);
    Mat4 view=identity();
    view.value[0]=side.x; view.value[4]=side.y; view.value[8]=side.z;
    view.value[1]=real_up.x; view.value[5]=real_up.y; view.value[9]=real_up.z;
    view.value[2]=-direction.x; view.value[6]=-direction.y; view.value[10]=-direction.z;
    view.value[12]=-dot(side,eye); view.value[13]=-dot(real_up,eye); view.value[14]=dot(direction,eye);
    Mat4 projection=identity();
    projection.value[0]=1.0f/settings.shadowExtent;
    projection.value[5]=-1.0f/settings.shadowExtent;
    projection.value[10]=1.0f/(0.1f-20.0f);
    projection.value[14]=0.1f/(0.1f-20.0f);
    return multiply(projection,view);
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
		vmaFlushAllocation(graphics::internal::context.allocator, result.allocation, 0, size);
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

bool immediateSubmit(const std::function<void(VkCommandBuffer)>& record) {
    const auto& c = graphics::internal::context;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo pi{.sType=VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags=VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, .queueFamilyIndex=c.graphics_queue_index};
    if (vkCreateCommandPool(c.device, &pi, nullptr, &pool) != VK_SUCCESS) return false;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo ai{.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool=pool, .level=VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount=1};
    bool ok = vkAllocateCommandBuffers(c.device, &ai, &cmd) == VK_SUCCESS;
    VkCommandBufferBeginInfo bi{.sType=VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    if (ok) ok = vkBeginCommandBuffer(cmd, &bi) == VK_SUCCESS;
    if (ok) { record(cmd); ok = vkEndCommandBuffer(cmd) == VK_SUCCESS; }
    VkSubmitInfo si{.sType=VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount=1, .pCommandBuffers=&cmd};
    if (ok) ok = vkQueueSubmit(c.graphics_queue, 1, &si, VK_NULL_HANDLE) == VK_SUCCESS;
    if (ok) ok = vkQueueWaitIdle(c.graphics_queue) == VK_SUCCESS;
    vkDestroyCommandPool(c.device, pool, nullptr);
    return ok;
}

bool uploadBuffer(VkDeviceSize size, VkBufferUsageFlags usage, const void* data, Buffer& result) {
    const auto& c = graphics::internal::context;
    Buffer staging;
    if (!createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, data, staging)) return false;
    VkBufferCreateInfo bi{.sType=VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size=size, .usage=usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, .sharingMode=VK_SHARING_MODE_EXCLUSIVE};
    VmaAllocationCreateInfo ai{}; ai.usage=VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE; ai.requiredFlags=VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    bool ok = vmaCreateBuffer(c.allocator, &bi, &ai, &result.buffer, &result.allocation, nullptr) == VK_SUCCESS;
    if (ok) ok = immediateSubmit([&](VkCommandBuffer cmd) { VkBufferCopy copy{.size=size}; vkCmdCopyBuffer(cmd, staging.buffer, result.buffer, 1, &copy); });
    destroyBuffer(staging);
    return ok;
}

bool createTexture(const char* path, VkImage& texture_image, VmaAllocation& texture_allocation,
                   VkImageView& texture_view, VkSampler& texture_sampler) {
    const auto& c = graphics::internal::context;
    int w=0,h=0,channels=0;
    stbi_uc* pixels=stbi_load(path, &w, &h, &channels, STBI_rgb_alpha);
    if (!pixels) { std::cerr << "Failed to load " << path << ": " << stbi_failure_reason() << "\n"; return false; }
    VkDeviceSize size=static_cast<VkDeviceSize>(w)*h*4;
    Buffer staging;
    bool ok=createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, pixels, staging);
    stbi_image_free(pixels);
    if (!ok) return false;
    VkImageCreateInfo ii{.sType=VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType=VK_IMAGE_TYPE_2D, .format=VK_FORMAT_R8G8B8A8_SRGB, .extent={static_cast<uint32_t>(w),static_cast<uint32_t>(h),1}, .mipLevels=1, .arrayLayers=1, .samples=VK_SAMPLE_COUNT_1_BIT, .tiling=VK_IMAGE_TILING_OPTIMAL, .usage=VK_IMAGE_USAGE_TRANSFER_DST_BIT|VK_IMAGE_USAGE_SAMPLED_BIT, .sharingMode=VK_SHARING_MODE_EXCLUSIVE, .initialLayout=VK_IMAGE_LAYOUT_UNDEFINED};
    VmaAllocationCreateInfo ai{}; ai.usage=VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE; ai.requiredFlags=VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    ok=vmaCreateImage(c.allocator, &ii, &ai, &texture_image, &texture_allocation, nullptr)==VK_SUCCESS;
    if (ok) ok=immediateSubmit([&](VkCommandBuffer cmd) {
        VkImageMemoryBarrier b{.sType=VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .srcAccessMask=0, .dstAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT, .oldLayout=VK_IMAGE_LAYOUT_UNDEFINED, .newLayout=VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, .srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED, .image=texture_image, .subresourceRange={VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1}};
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,0,0,nullptr,0,nullptr,1,&b);
        VkBufferImageCopy copy{.imageSubresource={VK_IMAGE_ASPECT_COLOR_BIT,0,0,1},.imageExtent={static_cast<uint32_t>(w),static_cast<uint32_t>(h),1}};
        vkCmdCopyBufferToImage(cmd,staging.buffer,texture_image,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,1,&copy);
        b.srcAccessMask=VK_ACCESS_TRANSFER_WRITE_BIT; b.dstAccessMask=VK_ACCESS_SHADER_READ_BIT; b.oldLayout=VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL; b.newLayout=VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        vkCmdPipelineBarrier(cmd,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,0,0,nullptr,0,nullptr,1,&b);
    });
    destroyBuffer(staging);
    if (!ok) return false;
    VkImageViewCreateInfo vi{.sType=VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,.image=texture_image,.viewType=VK_IMAGE_VIEW_TYPE_2D,.format=VK_FORMAT_R8G8B8A8_SRGB,.subresourceRange={VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1}};
    if(vkCreateImageView(c.device,&vi,nullptr,&texture_view)!=VK_SUCCESS) return false;
    VkSamplerCreateInfo si{.sType=VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,.magFilter=VK_FILTER_LINEAR,.minFilter=VK_FILTER_LINEAR,.mipmapMode=VK_SAMPLER_MIPMAP_MODE_LINEAR,.addressModeU=VK_SAMPLER_ADDRESS_MODE_REPEAT,.addressModeV=VK_SAMPLER_ADDRESS_MODE_REPEAT,.addressModeW=VK_SAMPLER_ADDRESS_MODE_REPEAT,.maxLod=0};
    return vkCreateSampler(c.device,&si,nullptr,&texture_sampler)==VK_SUCCESS;
}

bool createShadowMap() {
    const auto& c=graphics::internal::context;
    VkFormatProperties properties{};
    vkGetPhysicalDeviceFormatProperties(c.physical_device, VK_FORMAT_D32_SFLOAT, &properties);
    if ((properties.optimalTilingFeatures & (VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)) !=
        (VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)) {
        std::cerr << "D32 shadow map format is not supported\n"; return false;
    }
    VkImageCreateInfo image{.sType=VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,.imageType=VK_IMAGE_TYPE_2D,.format=VK_FORMAT_D32_SFLOAT,
        .extent={shadow_map_size,shadow_map_size,1},.mipLevels=1,.arrayLayers=1,.samples=VK_SAMPLE_COUNT_1_BIT,
        .tiling=VK_IMAGE_TILING_OPTIMAL,.usage=VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT|VK_IMAGE_USAGE_SAMPLED_BIT,
        .sharingMode=VK_SHARING_MODE_EXCLUSIVE,.initialLayout=VK_IMAGE_LAYOUT_UNDEFINED};
    VmaAllocationCreateInfo allocation{}; allocation.usage=VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if (vmaCreateImage(c.allocator,&image,&allocation,&shadow_image,&shadow_allocation,nullptr)!=VK_SUCCESS) return false;
    VkImageViewCreateInfo view{.sType=VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,.image=shadow_image,.viewType=VK_IMAGE_VIEW_TYPE_2D,
        .format=VK_FORMAT_D32_SFLOAT,.subresourceRange={VK_IMAGE_ASPECT_DEPTH_BIT,0,1,0,1}};
    if (vkCreateImageView(c.device,&view,nullptr,&shadow_view)!=VK_SUCCESS) return false;
    VkSamplerCreateInfo sampler{.sType=VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,.magFilter=VK_FILTER_NEAREST,.minFilter=VK_FILTER_NEAREST,
        .mipmapMode=VK_SAMPLER_MIPMAP_MODE_NEAREST,.addressModeU=VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .addressModeV=VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,.addressModeW=VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
        .compareEnable=VK_TRUE,.compareOp=VK_COMPARE_OP_LESS,.maxLod=0,.borderColor=VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE};
    return vkCreateSampler(c.device,&sampler,nullptr,&shadow_sampler)==VK_SUCCESS;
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
	uniform_data.lightViewProjection = lightMatrix();
	uniform_data.lightDirection = {settings.lightX, settings.lightY, settings.lightZ, 0.0f};
	uniform_data.lightColorIntensity = {settings.lightR, settings.lightG, settings.lightB, settings.lightIntensity};
	uniform_data.ambientMaterial = {settings.ambientR, settings.ambientG, settings.ambientB, 0.0f};
	uniform_data.diffuseMaterial = {settings.diffuseR, settings.diffuseG, settings.diffuseB, 0.0f};
	uniform_data.specularShininess = {settings.specularR, settings.specularG, settings.specularB, settings.shininess};
	uniform_data.cameraPosition = {settings.cameraX, settings.cameraY, settings.cameraZ, 1.0f};

	void* mapped_data = nullptr;
	if (vmaMapMemory(context.allocator, uniform_buffer.allocation, &mapped_data) == VK_SUCCESS) {
		std::memcpy(mapped_data, &uniform_data, sizeof(uniform_data));
        uniform_data.model = identity();
        uniform_data.mvp = multiply(projection, view);
        std::memcpy(static_cast<char*>(mapped_data) + uniform_stride, &uniform_data, sizeof(uniform_data));
        vmaFlushAllocation(context.allocator, uniform_buffer.allocation, 0, uniform_stride * 2);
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
	std::array<Vertex, 12> base_vertices{};
	for (size_t vertex_index = 0; vertex_index < base_vertices.size(); ++vertex_index) {
		const float x = positions[vertex_index * 3];
		const float y = positions[vertex_index * 3 + 1];
		const float z = positions[vertex_index * 3 + 2];
		const float length = std::sqrt(x * x + y * y + z * z);
		base_vertices[vertex_index] = { { x, y, z }, { x / length, y / length, z / length }, {} };
	}
	constexpr std::array<uint16_t, 60> indices = {
		0, 11, 5,  0, 5, 1,  0, 1, 7,  0, 7, 10,  0, 10, 11,
		1, 5, 9,  5, 11, 4,  11, 10, 2,  10, 7, 6,  7, 1, 8,
		3, 9, 4,  3, 4, 2,  3, 2, 6,  3, 6, 8,  3, 8, 9,
		4, 9, 5,  2, 4, 11,  6, 2, 10,  8, 6, 7,  9, 8, 1,
	};
	std::array<Vertex, 60> vertices{};
    std::array<uint16_t, 60> mapped_indices{};
    for (size_t i=0; i<indices.size(); ++i) {
        vertices[i]=base_vertices[indices[i]];
        const float uv[3][2]={{0.5f,0.0f},{0.0f,1.0f},{1.0f,1.0f}};
        vertices[i].uv[0]=uv[i%3][0]; vertices[i].uv[1]=uv[i%3][1];
        mapped_indices[i]=static_cast<uint16_t>(i);
    }
    index_count = static_cast<uint32_t>(mapped_indices.size());

	const std::array<Vertex,4> floor_vertices = {{
        {{-5.0f,-2.0f,-5.0f},{0,1,0},{0,0}}, {{5.0f,-2.0f,-5.0f},{0,1,0},{4,0}},
        {{5.0f,-2.0f,5.0f},{0,1,0},{4,4}}, {{-5.0f,-2.0f,5.0f},{0,1,0},{0,4}} }};
    const std::array<uint16_t,6> floor_indices={0,1,2,0,2,3};
    VkPhysicalDeviceProperties device_properties{};
    vkGetPhysicalDeviceProperties(context.physical_device,&device_properties);
    VkDeviceSize alignment=device_properties.limits.minUniformBufferOffsetAlignment;
    uniform_stride = alignment ? (sizeof(UniformBufferObject)+alignment-1)/alignment*alignment : sizeof(UniformBufferObject);
    if (!uploadBuffer(sizeof(floor_vertices),VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,floor_vertices.data(),floor_vertex_buffer) ||
        !uploadBuffer(sizeof(floor_indices),VK_BUFFER_USAGE_INDEX_BUFFER_BIT,floor_indices.data(),floor_index_buffer) ||
        !createShadowMap()) return false;
    if (!uploadBuffer(sizeof(vertices), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, vertices.data(), vertex_buffer) ||
	    !uploadBuffer(sizeof(mapped_indices), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, mapped_indices.data(), index_buffer) ||
	    !createBuffer(uniform_stride * 2, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, nullptr, uniform_buffer) || !createTexture("textures/albedo.png", texture_image, texture_allocation, texture_view, texture_sampler) ||
        !createTexture("textures/wood.png", floor_texture_image, floor_texture_allocation, floor_texture_view, floor_texture_sampler)) {
		return false;
	}

	const VkDescriptorSetLayoutBinding uniform_binding = {
		.binding = 0,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
		.descriptorCount = 1,
		.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
	};
	const VkDescriptorSetLayoutBinding bindings[] = {uniform_binding, {.binding=1, .descriptorType=VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount=1, .stageFlags=VK_SHADER_STAGE_FRAGMENT_BIT}, {.binding=2, .descriptorType=VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount=1, .stageFlags=VK_SHADER_STAGE_FRAGMENT_BIT}};
    const VkDescriptorSetLayoutCreateInfo descriptor_layout_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 3,
		.pBindings = bindings,
	};
	if (vkCreateDescriptorSetLayout(context.device, &descriptor_layout_info, nullptr,
		                            &descriptor_set_layout) != VK_SUCCESS) {
		return false;
	}

	const VkDescriptorPoolSize pool_size = {
		.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
		.descriptorCount = 2,
	};
	const VkDescriptorPoolSize pool_sizes[] = {pool_size, {.type=VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,.descriptorCount=4}};
    const VkDescriptorPoolCreateInfo pool_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = 2,
		.poolSizeCount = 2,
		.pPoolSizes = pool_sizes,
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
    if (vkAllocateDescriptorSets(context.device, &allocate_info, &floor_descriptor_set) != VK_SUCCESS) {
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
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
		.pBufferInfo = &uniform_info,
	};
	VkDescriptorImageInfo image_info{.sampler=texture_sampler,.imageView=texture_view,.imageLayout=VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet image_write{.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,.dstSet=descriptor_set,.dstBinding=1,.descriptorCount=1,.descriptorType=VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,.pImageInfo=&image_info};
    vkUpdateDescriptorSets(context.device, 1, &descriptor_write, 0, nullptr);
    vkUpdateDescriptorSets(context.device, 1, &image_write, 0, nullptr);
    VkDescriptorImageInfo shadow_info{.sampler=shadow_sampler,.imageView=shadow_view,.imageLayout=VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet shadow_write{.sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,.dstSet=descriptor_set,.dstBinding=2,.descriptorCount=1,.descriptorType=VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,.pImageInfo=&shadow_info};
    vkUpdateDescriptorSets(context.device,1,&shadow_write,0,nullptr);
    VkDescriptorImageInfo floor_image_info{.sampler=floor_texture_sampler,.imageView=floor_texture_view,.imageLayout=VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet floor_writes[] = {descriptor_write, image_write, shadow_write};
    for (auto& write : floor_writes) write.dstSet = floor_descriptor_set;
    floor_writes[1].pImageInfo = &floor_image_info;
    vkUpdateDescriptorSets(context.device, 3, floor_writes, 0, nullptr);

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
        { .location = 2, .binding = 0, .format = VK_FORMAT_R32G32_SFLOAT, .offset = offsetof(Vertex, uv) },
	};
	const VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &vertex_binding,
		.vertexAttributeDescriptionCount = 3,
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
	std::vector<uint32_t> shadow_code;
    VkShaderModule shadow_shader=VK_NULL_HANDLE;
    if (pipeline_result != VK_SUCCESS || !readShader("shaders/shadow.vert.spv",shadow_code) || !createShaderModule(shadow_code,shadow_shader)) return false;
    VkPipelineShaderStageCreateInfo shadow_stage{.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,.stage=VK_SHADER_STAGE_VERTEX_BIT,.module=shadow_shader,.pName="main"};
    VkPipelineVertexInputStateCreateInfo shadow_input=vertex_input;
    shadow_input.vertexAttributeDescriptionCount=1;
    VkPipelineRasterizationStateCreateInfo shadow_raster=rasterization;
    shadow_raster.depthBiasEnable=VK_TRUE;
    VkDynamicState shadow_dynamic_states[]={VK_DYNAMIC_STATE_VIEWPORT,VK_DYNAMIC_STATE_SCISSOR,VK_DYNAMIC_STATE_DEPTH_BIAS};
    VkPipelineDynamicStateCreateInfo shadow_dynamic{.sType=VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,.dynamicStateCount=3,.pDynamicStates=shadow_dynamic_states};
    VkPipelineColorBlendStateCreateInfo shadow_blend{.sType=VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    VkPipelineRenderingCreateInfo rendering{.sType=VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,.depthAttachmentFormat=VK_FORMAT_D32_SFLOAT};
    VkGraphicsPipelineCreateInfo shadow_info_pipeline=pipeline_info;
    shadow_info_pipeline.pNext=&rendering; shadow_info_pipeline.stageCount=1; shadow_info_pipeline.pStages=&shadow_stage;
    shadow_info_pipeline.pVertexInputState=&shadow_input; shadow_info_pipeline.pRasterizationState=&shadow_raster;
    shadow_info_pipeline.pColorBlendState=&shadow_blend; shadow_info_pipeline.pDynamicState=&shadow_dynamic; shadow_info_pipeline.renderPass=VK_NULL_HANDLE;
    VkResult shadow_result=vkCreateGraphicsPipelines(context.device,VK_NULL_HANDLE,1,&shadow_info_pipeline,nullptr,&shadow_pipeline);
    vkDestroyShaderModule(context.device,shadow_shader,nullptr);
    vkDestroyShaderModule(context.device, fragment_shader, nullptr);
	vkDestroyShaderModule(context.device, vertex_shader, nullptr);
	return shadow_result == VK_SUCCESS;
}

void shutdown() {
	auto& context = graphics::internal::context;
	vkQueueWaitIdle(context.graphics_queue);
	vkDestroyPipeline(context.device, shadow_pipeline, nullptr);
	vkDestroyPipeline(context.device, pipeline, nullptr);
	vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
	vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
	vkDestroyDescriptorSetLayout(context.device, descriptor_set_layout, nullptr);
	vkDestroySampler(context.device, floor_texture_sampler, nullptr);
    vkDestroyImageView(context.device, floor_texture_view, nullptr);
    if (floor_texture_image) vmaDestroyImage(context.allocator, floor_texture_image, floor_texture_allocation);
    vkDestroySampler(context.device, texture_sampler, nullptr);
	vkDestroyImageView(context.device, texture_view, nullptr);
	if (texture_image) vmaDestroyImage(context.allocator, texture_image, texture_allocation);
	vkDestroySampler(context.device, shadow_sampler, nullptr);
	vkDestroyImageView(context.device, shadow_view, nullptr);
	if (shadow_image) vmaDestroyImage(context.allocator, shadow_image, shadow_allocation);
	destroyBuffer(floor_vertex_buffer);
	destroyBuffer(floor_index_buffer);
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
		ImGui::SliderFloat("Shadow projection half-size", &settings.shadowExtent, 2.0f, 10.0f);
		ImGui::SliderFloat("Shadow depth bias", &settings.depthBias, 0.0f, 5.0f);
		ImGui::ColorEdit3("Light color", &settings.lightR);
		ImGui::SliderFloat("Intensity", &settings.lightIntensity, 0.0f, 4.0f);
	}
	if (ImGui::CollapsingHeader("Blinn-Phong material", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::ColorEdit3("Ambient", &settings.ambientR);
		ImGui::Text("Albedo: texture");
		ImGui::ColorEdit3("Specular", &settings.specularR);
		ImGui::SliderFloat("Shininess", &settings.shininess, 1.0f, 128.0f);
	}
	ImGui::End();
	current_frame_time = time;
}

void render(const graphics::internal::FrameData& fd) {
	auto& context = graphics::internal::context;
	updateUniformBuffer(current_frame_time);

	vkResetCommandBuffer(fd.command_buffer, 0);

	const VkCommandBufferBeginInfo begin_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	vkBeginCommandBuffer(fd.command_buffer, &begin_info);

    // Discard the old depth contents and render a fresh shadow map every frame.
    VkImageMemoryBarrier shadow_barrier{.sType=VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask=0,.dstAccessMask=VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
        .oldLayout=VK_IMAGE_LAYOUT_UNDEFINED,.newLayout=VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        .srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED,.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED,
        .image=shadow_image,.subresourceRange={VK_IMAGE_ASPECT_DEPTH_BIT,0,1,0,1}};
    vkCmdPipelineBarrier(fd.command_buffer,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
                         0,0,nullptr,0,nullptr,1,&shadow_barrier);
    VkRenderingAttachmentInfo shadow_attachment{.sType=VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,.imageView=shadow_view,
        .imageLayout=VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,.loadOp=VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp=VK_ATTACHMENT_STORE_OP_STORE,.clearValue={.depthStencil={1.0f,0}}};
    VkRenderingInfo shadow_render{.sType=VK_STRUCTURE_TYPE_RENDERING_INFO,.renderArea={{0,0},{shadow_map_size,shadow_map_size}},
        .layerCount=1,.pDepthAttachment=&shadow_attachment};
    vkCmdBeginRendering(fd.command_buffer,&shadow_render);
    VkViewport shadow_viewport{0,0,static_cast<float>(shadow_map_size),static_cast<float>(shadow_map_size),0,1};
    VkRect2D shadow_scissor{{0,0},{shadow_map_size,shadow_map_size}};
    vkCmdSetViewport(fd.command_buffer,0,1,&shadow_viewport);
    vkCmdSetScissor(fd.command_buffer,0,1,&shadow_scissor);
    vkCmdSetDepthBias(fd.command_buffer,settings.depthBias,0,1.0f);
    vkCmdBindPipeline(fd.command_buffer,VK_PIPELINE_BIND_POINT_GRAPHICS,shadow_pipeline);
    const VkDeviceSize shadow_offset=0;
    uint32_t object_offset=0;
    vkCmdBindDescriptorSets(fd.command_buffer,VK_PIPELINE_BIND_POINT_GRAPHICS,pipeline_layout,0,1,&descriptor_set,1,&object_offset);
    vkCmdBindVertexBuffers(fd.command_buffer,0,1,&vertex_buffer.buffer,&shadow_offset);
    vkCmdBindIndexBuffer(fd.command_buffer,index_buffer.buffer,0,VK_INDEX_TYPE_UINT16);
    vkCmdDrawIndexed(fd.command_buffer,index_count,1,0,0,0);
    object_offset=static_cast<uint32_t>(uniform_stride);
    vkCmdBindDescriptorSets(fd.command_buffer,VK_PIPELINE_BIND_POINT_GRAPHICS,pipeline_layout,0,1,&descriptor_set,1,&object_offset);
    vkCmdBindVertexBuffers(fd.command_buffer,0,1,&floor_vertex_buffer.buffer,&shadow_offset);
    vkCmdBindIndexBuffer(fd.command_buffer,floor_index_buffer.buffer,0,VK_INDEX_TYPE_UINT16);
    vkCmdDrawIndexed(fd.command_buffer,6,1,0,0,0);
    vkCmdEndRendering(fd.command_buffer);
    shadow_barrier.srcAccessMask=VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    shadow_barrier.dstAccessMask=VK_ACCESS_SHADER_READ_BIT;
    shadow_barrier.oldLayout=VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    shadow_barrier.newLayout=VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    vkCmdPipelineBarrier(fd.command_buffer,VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT|VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,0,0,nullptr,0,nullptr,1,&shadow_barrier);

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
	const uint32_t dynamic_offset = 0;
	vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
	vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);
	vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
	vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
	                       0, 1, &descriptor_set, 1, &dynamic_offset);
	vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vertex_buffer.buffer, &offset);
	vkCmdBindIndexBuffer(fd.command_buffer, index_buffer.buffer, 0, VK_INDEX_TYPE_UINT16);
	vkCmdDrawIndexed(fd.command_buffer, index_count, 1, 0, 0, 0);
    const uint32_t floor_offset=static_cast<uint32_t>(uniform_stride);
    vkCmdBindDescriptorSets(fd.command_buffer,VK_PIPELINE_BIND_POINT_GRAPHICS,pipeline_layout,0,1,&floor_descriptor_set,1,&floor_offset);
    vkCmdBindVertexBuffers(fd.command_buffer,0,1,&floor_vertex_buffer.buffer,&offset);
    vkCmdBindIndexBuffer(fd.command_buffer,floor_index_buffer.buffer,0,VK_INDEX_TYPE_UINT16);
    vkCmdDrawIndexed(fd.command_buffer,6,1,0,0,0);

	vkCmdEndRenderPass(fd.command_buffer);

	vkEndCommandBuffer(fd.command_buffer);
}
} // namespace application
