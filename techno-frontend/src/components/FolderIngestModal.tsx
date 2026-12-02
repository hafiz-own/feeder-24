import { useRef, useState } from 'react'
import { FolderUp, Play, Server, X } from 'lucide-react'
import { MagneticButton } from './MagneticButton'

interface FolderIngestModalProps {
  open: boolean
  cutoff?: number
  onClose: () => void
  onRunFiles: (files: File[]) => void
  onRunPath: (folderPath: string) => void
}

const EXPECTED_FILES = [
  'meter_readings.csv',
  'shedding_log.csv',
  'trip_log.csv',
  'weather.csv',
  'task_a_rows.csv',
  'task_b_rows.csv',
  'station_supply.csv',
]

export function FolderIngestModal({
  open,
  cutoff,
  onClose,
  onRunFiles,
  onRunPath,
}: FolderIngestModalProps) {
  const [selectedFiles, setSelectedFiles] = useState<File[]>([])
  const [folderPath, setFolderPath] = useState('data/test')
  const [tab, setTab] = useState<'upload' | 'path'>('upload')
  const inputRef = useRef<HTMLInputElement>(null)

  if (!open) return null

  const handleFilePick = (e: React.ChangeEvent<HTMLInputElement>) => {
    const list = Array.from(e.target.files ?? [])
    setSelectedFiles(list)
  }

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault()
    const list = Array.from(e.dataTransfer.files ?? [])
    if (list.length > 0) setSelectedFiles(list)
  }

  const fileNames = new Set(selectedFiles.map((f) => f.name.toLowerCase()))

  return (
    <div className="fixed inset-0 z-[70] flex items-center justify-center bg-black/80 backdrop-blur-md p-4">
      <div className="relative w-full max-w-2xl rounded-2xl bg-[#0E1014] border border-[#F4F3EE]/20 p-6 md:p-8 shadow-2xl">
        <button
          onClick={onClose}
          data-cursor="CLOSE"
          className="absolute top-5 right-5 p-2 rounded-full bg-[#14171D] text-[#8B8F99] hover:text-[#F4F3EE] cursor-pointer"
        >
          <X className="w-4 h-4" />
        </button>

        <h2 className="font-display text-2xl md:text-3xl font-bold uppercase tracking-tight mb-2">
          Ingest Test Window Folder
        </h2>
        <p className="text-sm text-[#8B8F99] mb-6">
          Provide a folder in the <code className="font-mono-tech text-[#F4F3EE]">data/test</code> layout. Trained
          models run end-to-end with zero manual editing.
        </p>

        {/* Mode Tabs */}
        <div className="flex gap-2 mb-5">
          <button
            onClick={() => setTab('upload')}
            className={`px-4 py-2 rounded-full font-mono-tech text-xs uppercase tracking-wider cursor-pointer transition-colors ${
              tab === 'upload'
                ? 'bg-[#E8FF3B] text-[#07080A] font-semibold'
                : 'bg-[#14171D] text-[#8B8F99] hover:text-[#F4F3EE]'
            }`}
          >
            Upload Folder / CSVs
          </button>
          <button
            onClick={() => setTab('path')}
            className={`px-4 py-2 rounded-full font-mono-tech text-xs uppercase tracking-wider cursor-pointer transition-colors ${
              tab === 'path'
                ? 'bg-[#00F0FF] text-[#07080A] font-semibold'
                : 'bg-[#14171D] text-[#8B8F99] hover:text-[#F4F3EE]'
            }`}
          >
            Local Server Path
          </button>
        </div>

        {tab === 'upload' ? (
          <div
            onDragOver={(e) => e.preventDefault()}
            onDrop={handleDrop}
            onClick={() => inputRef.current?.click()}
            data-cursor="DROP"
            className="rounded-xl border border-dashed border-[#F4F3EE]/25 bg-[#07080A] p-6 text-center hover:border-[#E8FF3B]/70 transition-colors cursor-pointer mb-5"
          >
            <input
              ref={inputRef}
              type="file"
              multiple
              webkitdirectory=""
              onChange={handleFilePick}
              className="hidden"
            />
            <FolderUp className="w-8 h-8 text-[#E8FF3B] mx-auto mb-3" />
            <div className="font-medium text-sm text-[#F4F3EE] mb-1">
              {selectedFiles.length > 0
                ? `${selectedFiles.length} files staged for inference`
                : 'Click to select data/test folder or drag CSV files here'}
            </div>
            <div className="font-mono-tech text-[11px] text-[#8B8F99]">
              Supports full test directory or individual CSV exports
            </div>

            <div className="mt-4 flex flex-wrap justify-center gap-1.5">
              {EXPECTED_FILES.map((name) => {
                const matched = fileNames.has(name)
                return (
                  <span
                    key={name}
                    className={`px-2 py-0.5 rounded font-mono-tech text-[10px] border ${
                      matched
                        ? 'bg-[#10B981]/15 border-[#10B981]/40 text-[#10B981]'
                        : 'bg-[#14171D] border-[#F4F3EE]/10 text-[#8B8F99]'
                    }`}
                  >
                    {name}
                  </span>
                )
              })}
            </div>
          </div>
        ) : (
          <div className="rounded-xl bg-[#07080A] border border-[#F4F3EE]/15 p-5 mb-5">
            <label className="block font-mono-tech text-xs text-[#8B8F99] uppercase mb-2">
              Backend Directory Path (relative or absolute)
            </label>
            <div className="flex items-center gap-3 bg-[#14171D] border border-[#F4F3EE]/15 rounded-lg px-3.5 py-2.5">
              <Server className="w-4 h-4 text-[#00F0FF]" />
              <input
                type="text"
                value={folderPath}
                onChange={(e) => setFolderPath(e.target.value)}
                placeholder="data/test"
                className="w-full bg-transparent font-mono-tech text-sm text-[#F4F3EE] focus:outline-none"
              />
            </div>
          </div>
        )}

        {/* Classification Threshold Control */}
        <div className="rounded-xl bg-[#14171D] border border-[#F4F3EE]/10 p-4 mb-6">
          <div className="flex items-center justify-between">
            <span className="font-mono-tech text-xs uppercase text-[#8B8F99]">
              Trip Flag Cut-off (fixed, chosen on CV)
            </span>
            <span className="font-mono-tech text-sm font-bold text-[#E8FF3B]">{cutoff?.toFixed(4) ?? '0.1437'}</span>
          </div>
        </div>

        <div className="flex items-center justify-end gap-3">
          <button
            onClick={onClose}
            className="px-5 py-2.5 rounded-full font-mono-tech text-xs uppercase text-[#8B8F99] hover:text-[#F4F3EE] cursor-pointer"
          >
            Cancel
          </button>
          <MagneticButton
            cursorLabel="RUN"
            onClick={() => {
              if (tab === 'upload' && selectedFiles.length === 0) return inputRef.current?.click()
              if (tab === 'upload') {
                onRunFiles(selectedFiles)
              } else {
                onRunPath(folderPath)
              }
            }}
            className="inline-flex items-center gap-2 px-6 py-3 rounded-full bg-[#E8FF3B] text-[#07080A] font-semibold text-xs uppercase tracking-wider hover:bg-[#f2ff75] cursor-pointer"
          >
            <Play className="w-3.5 h-3.5 fill-current" />
            <span>Execute Inference</span>
          </MagneticButton>
        </div>
      </div>
    </div>
  )
}
