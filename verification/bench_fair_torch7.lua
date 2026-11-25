-- Run from the verified fb.resnet.torch source directory on one A800.
local torch = require 'torch'
local cutorch = require 'cutorch'
local optim = require 'optim'
local ffi = require 'ffi'
local models = require 'models/init'

ffi.cdef[[
int nvtxRangePushA(const char *message);
int nvtxRangePop(void);
int cudaProfilerStart(void);
int cudaProfilerStop(void);
]]
local nvtx = ffi.load(assert(os.getenv('BENCH_NVTX_LIBRARY')))
local cuda = ffi.load('libcudart.so.12')
local fixture = assert(arg[1])
local warmup = assert(tonumber(arg[2]))
local batches = assert(tonumber(arg[3]))
torch.setnumthreads(1)
torch.manualSeed(2026)
cutorch.manualSeed(2026)
assert(cutorch.getDeviceCount() == 1, 'Select one GPU')

local model, criterion = models.setup({
   dataset = 'imagenet', netType = 'resnet', depth = 50, shortcutType = 'B',
   retrain = 'none', tensorType = 'torch.CudaTensor', cudnn = 'fastest',
   shareGradInput = true, nGPU = 1,
})
local parameters, gradients = model:getParameters()
local cpuInput = torch.FloatTensor(64, 3, 224, 224):normal()
local input = cpuInput:cuda()
local target = torch.range(1, 64):long():cudaLong()

local function writeTensor(name, tensor)
   local file = torch.DiskFile(fixture .. '/' .. name .. '.f32', 'w'):binary()
   file:writeFloat(tensor:float():contiguous():storage())
   file:close()
end

if os.getenv('BENCH_WRITE_FIXTURE') == '1' then
   model:evaluate()
   writeTensor('weights', parameters)
   writeTensor('input', cpuInput)
   writeTensor('logits', model:forward(input))
end
model:training()

local function traceMethod(module, method, label)
   local original = module[method]
   module[method] = function(self, ...)
      nvtx.nvtxRangePushA(label)
      local output = original(self, ...)
      nvtx.nvtxRangePop()
      return output
   end
end

model:apply(function(module)
   local kind = torch.type(module)
   if kind == 'cudnn.SpatialConvolution' then
      traceMethod(module, 'updateGradInput', 'conv_backward')
      traceMethod(module, 'accGradParameters', 'conv_backward')
   elseif kind == 'nn.SpatialBatchNormalization' then
      traceMethod(module, 'backward', 'bn_backward')
   end
end)

local state = {learningRate = 0.1, momentum = 0.9, dampening = 0,
               nesterov = true, weightDecay = 0.0001}
local function currentGradients()
   return criterion.output, gradients
end

local function step()
   local output = model:forward(input)
   criterion:forward(output, target)
   model:zeroGradParameters()
   criterion:backward(output, target)
   model:backward(input, criterion.gradInput)
   optim.sgd(currentGradients, parameters, state)
end

for _ = 1, warmup do step() end
cutorch.synchronize()
assert(cuda.cudaProfilerStart() == 0)
for _ = 1, batches do
   nvtx.nvtxRangePushA('train_batch')
   step()
   nvtx.nvtxRangePop()
end
cutorch.synchronize()
assert(cuda.cudaProfilerStop() == 0)
assert(criterion.output == criterion.output and math.abs(criterion.output) < math.huge)
print(('profiled_steps=%d parameters=%d last_loss=%.6f'):format(
   batches, parameters:nElement(), criterion.output))
