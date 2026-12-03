-- Loaded by a private timing copy of FAIR, never by the archived training recipe.
local ffi = require 'ffi'
ffi.cdef[[
int cudaProfilerStart(void);
int cudaProfilerStop(void);
void up_push(const char *);
void up_pop(void);
]]
local cuda = ffi.load('libcudart.so.12')
local nv = ffi.load(assert(os.getenv('UP_NVTX_BRIDGE')))
local function sync()
   local original = cutorch.getDevice()
   for i = 1, 4 do cutorch.setDevice(i); cutorch.synchronize() end
   cutorch.setDevice(original)
end
-- The fallback reduce performs dst:add(src) on the coordinating Lua thread.
-- Nsight later attributes that launch to this CPU range, not by kernel name.
for _, method in ipairs({'_reduce', '_broadcast', '_distribute', '_concat'}) do
   local base = assert(nn.DataParallelTable[method])
   nn.DataParallelTable[method] = function(self, ...)
      nv.up_push('fair:comm')
      local result = base(self, ...)
      nv.up_pop()
      return result
   end
end
return {
   begin_epoch = function() sync(); assert(cuda.cudaProfilerStart() == 0) end,
   end_epoch = function() sync(); assert(cuda.cudaProfilerStop() == 0) end,
   begin_step = function(epoch, n) nv.up_push(('fair:%d:%d'):format(epoch, n)) end,
   end_step = function() nv.up_pop() end,
}
