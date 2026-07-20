let unknownData = [];

async function loadUnknown(){

    const response =
        await fetch("/api/unknown");

    unknownData =
        await response.json();

    renderUnknown(unknownData);

}

function renderUnknown(data){

    const list =
        document.getElementById("unknown-list");

    list.innerHTML = "";

    if(data.length === 0){

        list.innerHTML = `
            <h3>No unknown questions found.</h3>
        `;

        return;

    }

    data.forEach(item=>{

        list.innerHTML += `

        <div class="knowledge-card">

            <h3>${item.created_at}</h3>

            <p><b>❓ Question</b></p>

            <pre>${item.question}</pre>

            <button onclick="deleteUnknown(${item.id})">
                🗑 Delete
            </button>

        </div>

        <br>

        `;

    });

}

function searchUnknown(){

    const keyword =
        document
        .getElementById("search-box")
        .value
        .toLowerCase();

    const filtered =
        unknownData.filter(item=>

            item.question
                .toLowerCase()
                .includes(keyword)

        );

    renderUnknown(filtered);

}

async function deleteUnknown(id){

    const ok =
        confirm("Delete this question?");

    if(!ok){

        return;

    }

    const response =
        await fetch(

            `/api/unknown/${id}`,

            {
                method:"DELETE"
            }

        );

    const result =
        await response.json();

    if(result.success){

        loadUnknown();

    }

}

async function deleteAllUnknown(){

    const ok =
        confirm("Delete ALL unknown questions?");

    if(!ok){

        return;

    }

    const response =
        await fetch(

            "/api/unknown",

            {
                method:"DELETE"
            }

        );

    const result =
        await response.json();

    if(result.success){

        alert("Deleted.");

        loadUnknown();

    }

}

loadUnknown();