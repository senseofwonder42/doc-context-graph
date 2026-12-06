import asyncio
import random

from doc_context.indexing.structured_responses import TocGeneratedResponse
from doc_context.indexing.toc import parsing_vlm
from tests.conftest import FakeLLM
from tests.test_build import make_pdf


class SlowVLM(FakeLLM):
    """Answers each chunk after a random delay; tracks concurrency; chunk 2 fails."""

    def __init__(self) -> None:
        super().__init__()
        self.in_flight = 0
        self.max_in_flight = 0
        self.images_per_call: list[int] = []

    async def acomplete_structured(self, messages, response_model, **kw):
        assert response_model is TocGeneratedResponse
        parts = messages[0]["content"]
        start = int(parts[0]["text"].split("The first image is page ")[1].split(",")[0])
        self.images_per_call.append(sum(p["type"] == "image_url" for p in parts))
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            await asyncio.sleep(random.uniform(0.01, 0.05))
            if start == 5:
                raise TimeoutError("timed out")
            return TocGeneratedResponse.model_validate(
                {
                    "items": [
                        {
                            "structure": str(start),
                            "title": f"Section {start}",
                            "physical_index": f"<physical_index_{start}>",
                        }
                    ]
                }
            )
        finally:
            self.in_flight -= 1


def test_vlm_structure_chunks_run_concurrently_in_order(tmp_path):
    pdf = make_pdf(tmp_path / "scan.pdf", [f"page {i}" for i in range(1, 11)])
    llm = SlowVLM()
    items = asyncio.run(
        parsing_vlm.regenerate_path_c_range_vlm(
            pdf, start_page=1, end_page=10, max_images_per_call=4, concurrency=2, llm=llm
        )
    )
    # 10 pages / 4 images -> chunks starting at 1, 5, 9; chunk 5 failed and is skipped
    assert llm.images_per_call.count(4) == 2 and llm.images_per_call.count(2) == 1
    assert [it["physical_index"] for it in items] == [1, 9]
    assert llm.max_in_flight == 2


def test_vlm_structure_concurrency_bound(tmp_path):
    pdf = make_pdf(tmp_path / "scan.pdf", [f"page {i}" for i in range(1, 9)])
    llm = SlowVLM()
    asyncio.run(
        parsing_vlm.regenerate_path_c_range_vlm(
            pdf, start_page=1, end_page=8, max_images_per_call=1, concurrency=3, llm=llm
        )
    )
    assert len(llm.images_per_call) == 8 and llm.max_in_flight == 3
